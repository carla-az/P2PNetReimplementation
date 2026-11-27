import math
import os
import sys
from typing import Iterable

import torch

import numpy as np
import time
import torchvision.transforms as standard_transforms
import cv2

from misc import MetricLogger, SmoothedValue, reduce_dict

def denormalize(tensor, mean, std):
    for channel, m, s in zip(tensor, mean, std):
        channel.mul_(s).add_(m)
    return tensor

class DeNormalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        print(tensor.shape)
        for t, m, s in zip(tensor, self.mean, self.std):
            print(t.shape, m, s)
            t.mul_(s).add_(m)
        return tensor

def vis(samples, targets, pred, vis_dir, des=None):
    '''
    samples -> tensor: [batch, 3, H, W]
    targets -> list of dict: [{'points':[], 'image_id': str}]
    pred -> list: [num_preds, 2]
    '''
    gts = [t['point'].tolist() for t in targets]

    pil_to_tensor = standard_transforms.ToTensor()

    restore_transform = standard_transforms.Compose([
        DeNormalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        standard_transforms.ToPILImage()
    ])
    # draw one by one
    for idx in range(samples.shape[0]):
        sample = restore_transform(samples[idx])
        sample = pil_to_tensor(sample.convert('RGB')).numpy() * 255
        sample_gt = sample.transpose([1, 2, 0])[:, :, ::-1].astype(np.uint8).copy()
        sample_pred = sample.transpose([1, 2, 0])[:, :, ::-1].astype(np.uint8).copy()

        max_len = np.max(sample_gt.shape)

        size = 2
        # draw gt
        for t in gts[idx]:
            sample_gt = cv2.circle(sample_gt, (int(t[0]), int(t[1])), size, (0, 255, 0), -1)
        # draw predictions
        for p in pred[idx]:
            sample_pred = cv2.circle(sample_pred, (int(p[0]), int(p[1])), size, (0, 0, 255), -1)

        name = targets[idx]['image_id']
        # save the visualized images
        if des is not None:
            cv2.imwrite(os.path.join(vis_dir, '{}_{}_gt_{}_pred_{}_gt.jpg'.format(int(name),
                                                des, len(gts[idx]), len(pred[idx]))), sample_gt)
            cv2.imwrite(os.path.join(vis_dir, '{}_{}_gt_{}_pred_{}_pred.jpg'.format(int(name),
                                                des, len(gts[idx]), len(pred[idx]))), sample_pred)
        else:
            cv2.imwrite(
                os.path.join(vis_dir, '{}_gt_{}_pred_{}_gt.jpg'.format(int(name), len(gts[idx]), len(pred[idx]))),
                sample_gt)
            cv2.imwrite(
                os.path.join(vis_dir, '{}_gt_{}_pred_{}_pred.jpg'.format(int(name), len(gts[idx]), len(pred[idx]))),
                sample_pred)

def vis(sample, target, pred, vis_dir):
    #sample=image tensor, target=dict with points, confidence and image id, pred=list of pred points
    sample=denormalize(sample, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) #values used for normalization
    sample=sample.cpu().numpy() * 255
    sample_gt=sample.transpose([1, 2, 0])[:, :, ::-1].astype(np.uint8).copy()
    sample_pred=sample_gt.copy() #circle drawing is done in place, so copying is needed

    #prepares image for cv2, which expects BGR instead of RGB, and [H, W, C] instead of [C, H, W]

    size = 2

    gt_points = target['point'].tolist()

    # draw gt
    for x, y in gt_points:
        cv2.circle(sample_gt, (int(x), int(y)), size, (0, 255, 0), -1)
    # draw predictions
    for x, y in pred:
        cv2.circle(sample_pred, (int(x), int(y)), size, (0, 0, 255), -1)

    img_id = target['image_id']

    # save the visualized images
    cv2.imwrite(
        os.path.join(vis_dir, '{}_gt_{}_pred_{}_gt.jpg'.format(int(img_id), len(gt_points), len(gt_points))),
        sample_gt)
    cv2.imwrite(
        os.path.join(vis_dir, '{}_gt_{}_pred_{}_pred.jpg'.format(int(img_id), len(gt_points), len(pred))),
        sample_pred)

# the training routine
def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    # iterate all training samples
    for samples, targets in data_loader:
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        # forward
        outputs = model(samples)
        # calc the losses
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        # reduce all losses
        loss_dict_reduced = reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)
        # backward
        optimizer.zero_grad()
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        # update logger
        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

# the inference routine
@torch.no_grad()
def evaluate_crowd_no_overlap(model, data_loader, device, vis_dir=None):
    model.eval()

    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    # run inference on all images to calc MAE
    maes = []
    mses = []
    for samples, targets in data_loader:
        samples = samples.to(device)

        outputs = model(samples)
        outputs_scores = torch.nn.functional.softmax(outputs['pred_logits'], -1)[:, :, 1][0]

        outputs_points = outputs['pred_points'][0]

        gt_cnt = targets[0]['point'].shape[0]
        # 0.5 is used by default
        threshold = 0.5

        points = outputs_points[outputs_scores > threshold].detach().cpu().numpy().tolist()
        predict_cnt = int((outputs_scores > threshold).sum())
        # if specified, save the visualized images
        if vis_dir is not None:
            vis(samples, targets, [points], vis_dir)
        # accumulate MAE, MSE
        mae = abs(predict_cnt - gt_cnt)
        mse = (predict_cnt - gt_cnt) * (predict_cnt - gt_cnt)
        maes.append(float(mae))
        mses.append(float(mse))
    # calc MAE, MSE
    mae = np.mean(maes)
    mse = np.sqrt(np.mean(mses))

    return mae, mse

@torch.no_grad()
def inference(model, data_loader, device, img_dir=None):
    model.eval()

    mae=[]
    mse=[]

    for samples, targets in data_loader:
        samples=samples.to(device)
        output = model(samples)

        samples=samples[0] #unpacks batch dim, since batch size is 1, no element is lost
        targets=targets[0]

        output_confidence=torch.nn.functional.softmax(output['pred_logits'], -1)[:, :, 1][0] #[:, :, 1] grabs the prob of being a person, [0] just unpacks as batch_size=1
        output_points=output['pred_points'][0] #[0] to unpack as batch_size=1

        filtered_points=output_points[output_confidence>0.5].tolist() #grab point if model is more sure that the point is a person than not
        num_predictions=len(filtered_points)
        expected_num=targets['point'].shape[0]

        mae.append(abs(num_predictions-expected_num))
        mse.append((num_predictions-expected_num)*(num_predictions-expected_num))

        if(img_dir is not None):
            vis(samples, targets, filtered_points, img_dir)

    mae=np.mean(mae)
    mse=np.sqrt(np.mean(mse))

    return mae, mse