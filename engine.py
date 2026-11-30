import os

import torch

import numpy as np
import cv2

def denormalize(tensor, mean, std):
    for channel, m, s in zip(tensor, mean, std):
        channel.mul_(s).add_(m)
    return tensor

def vis(sample, points, vis_dir, image_id, epoch=0):
    #sample=image tensor, target=dict with points, confidence and image id, pred=list of pred points, vis_dir = directory to save images
    sample=denormalize(sample, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) #values used for normalization
    sample=sample.cpu().numpy() * 255
    sample=sample.transpose([1, 2, 0])[:, :, ::-1].astype(np.uint8).copy()

    #prepares image for cv2, which expects BGR instead of RGB, and [H, W, C] instead of [C, H, W]

    size = 2

    # draw points 
    for x, y in points:
        cv2.circle(sample, (int(x), int(y)), size, (0, 255, 0), -1)

    # save the visualized images
    cv2.imwrite(os.path.join(vis_dir, '{}_epoch_{}_points_{}.jpg'.format(int(image_id), epoch, len(points))), sample)

def vis_gt(data_loader, vis_dir):
    for samples, targets in data_loader:
        samples=samples.to("cpu")
        targets=[{k: v.to("cpu") for k, v in t.items()} for t in targets]

        samples=samples[0] #unpacks batch dim, since batch size is 1, no element is lost
        targets=targets[0]

        points=targets['point'].tolist()
        image_id=targets['image_id'].item()

        vis(samples, points, vis_dir, image_id)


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
def inference(model, data_loader, device, img_dir=None, epoch=0):
    model.eval()

    mae=[]
    mse=[]

    for samples, targets in data_loader:
        samples=samples.to(device)
        output = model(samples)

        samples=samples[0] #unpacks batch dim, since batch size is 1, no element is lost
        targets=targets[0]

        output_confidence=torch.sigmoid(output['pred_confidence'])[0] #[:, :, 1] grabs the prob of being a person, [0] just unpacks as batch_size=1
        output_points=output['pred_points'][0] #[0] to unpack as batch_size=1

        filtered_points=output_points[output_confidence>0.5].tolist() #grab point if model is more sure that the point is a person than not
        num_predictions=len(filtered_points)
        expected_num=targets['point'].shape[0]

        mae.append(abs(num_predictions-expected_num))
        mse.append((num_predictions-expected_num)*(num_predictions-expected_num))

        if(img_dir is not None):
            vis(samples, filtered_points, img_dir, targets['image_id'].item(), epoch)

    mae=np.mean(mae)
    mse=np.sqrt(np.mean(mse))

    return mae, mse