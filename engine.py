import os

import torch

import numpy as np
import cv2

def denormalize(tensor, mean, std):
    for channel, m, s in zip(tensor, mean, std):
        channel.mul_(s).add_(m)
    return tensor

def vis(sample, target, pred, vis_dir):
    #sample=image tensor, target=dict with points, confidence and image id, pred=list of pred points, vis_dir = directory to save images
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

#training
def train_one_epoch(model, criterion, data_loader, optimizer, device, max_norm=0):
    model.train()
    criterion.train()
    loss_ce=[]
    loss_points=[]
    loss=[]
    for samples, targets in data_loader:
        samples=samples.to(device)
        targets=[{k: v.to(device) for k, v in t.items()} for t in targets]
        outputs=model(samples)

        loss_dict=criterion(outputs, targets)
        weight_dict=criterion.weight_dict

        losses=sum(loss_dict[k]*weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        optimizer.zero_grad()
        losses.backward()
        if max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        loss_ce.append(loss_dict["loss_ce"].item())
        loss_points.append(loss_dict["loss_points"].item())
        loss.append(losses.item())
    return {"loss": np.mean(loss), "loss_ce": np.mean(loss_ce), "loss_points": np.mean(loss_points)}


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