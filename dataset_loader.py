import cv2
import random
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as standard_transforms
import os
import torch
import torch.nn as nn
from misc import pad_by_block, resize_by_block

class CustomDataset(Dataset):
    def __init__(self, data_files, train=False):
        self.data_files=data_files.split(",")
        self.gt_map={} #generate a map between image file name and ground truth file name

        for file in self.data_files:
            with open(os.path.join("./datasets", file)) as f:
                for line in f:
                    image, gt = line.strip().split()
                    self.gt_map[image]=gt

        self.img_list=list(self.gt_map.keys()) #ensures that there is a way to index into the dataset

        self.length=len(self.img_list)
        self.transform=standard_transforms.Compose([standard_transforms.ToTensor(),
                            standard_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),])
                            #normalization using data from the IMAGENET dataset, considering that the vgg backbone is trained on it and expects images normalized this way
        self.train=train

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        assert idx <= len(self), 'index range error'

        img_path=self.img_list[idx]
        gt_path=self.gt_map[img_path]

        img, points=load_image(img_path, gt_path)

        img=self.transform(img) #image now has shape (C, H, W), and is normalized

        if self.train: #data augmentation
            #random scale
            smallest_dim=min(img.shape[1:])
            scale=random.uniform(0.7, 1.3)

            if scale*smallest_dim>128: #if scaling doesn't make the image smaller than min size
                img=nn.functional.interpolate(img.unsqueeze(0), scale_factor=scale, mode='bilinear', align_corners=True).squeeze(0) #mini-batch expected as first dim
                points*=scale

            img, points=crop_image(img, points)

            if random.random()<0.5: #image flip
                img=torch.flip(img, dims=[3]) #Horizontal flip
                for sample in points:
                    sample[:, 0]=128-sample[:, 0]
        else:
            img, points=resize_by_block(img, points)
            img=[img]
            points=[points]

        target = [{} for i in range(len(points))]
        for i, _ in enumerate(points):
            target[i]['point'] = torch.Tensor(points[i])
            image_id = int(img_path.split('/')[-1].split('.')[0].split('_')[-1])
            image_id = torch.Tensor([image_id]).long()
            target[i]['image_id'] = image_id
            target[i]['labels'] = torch.ones([len(points[i])]).long()

        return img, target


def load_image(img_path, ground_truth_path):
    img_path=os.path.join("./datasets", img_path)
    ground_truth_path=os.path.join("./datasets", ground_truth_path)
    img=cv2.imread(img_path)
    img=Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    points=[]
    with open(ground_truth_path) as f:
        for line in f:
            if(line=="\n"):
                continue
            point=line.strip().split(' ')
            points.append([float(point[0]), float(point[1])])


    return img, torch.tensor(points)

FINAL_IMAGE_DIMENSIONS=128

def crop_image(img, points, num_patches=4):
    res_Image=torch.zeros([num_patches, 3, FINAL_IMAGE_DIMENSIONS, FINAL_IMAGE_DIMENSIONS])
    res_points=[]
    for i in range(num_patches):
        x_start=random.randint(0, img.shape[2]-FINAL_IMAGE_DIMENSIONS)
        y_start=random.randint(0, img.shape[1]-FINAL_IMAGE_DIMENSIONS)
        x_end=x_start+FINAL_IMAGE_DIMENSIONS
        y_end=y_start+FINAL_IMAGE_DIMENSIONS
        #After torchvision transformed image to tensor, new shape is (C, H, W)
        res_Image[i]=img[:, y_start:y_end, x_start:x_end]

        #Generate boolean mask of points inside the crop
        points_mask=(points[:, 0]>=x_start) & (points[:, 0]<=x_end) & (points[:, 1]>=y_start) & (points[:, 1]<=y_end)
        newPoints=points[points_mask]

        newPoints[:, 0]-=x_start #compute new coordinates
        newPoints[:, 1]-=y_start
        res_points.append(newPoints)

    return res_Image, res_points

def loading_data():
    # the pre-proccssing transform
    transform = standard_transforms.Compose([
        standard_transforms.ToTensor(),
        standard_transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225]),
    ])
    # create the training dataset
    train_set = CustomDataset("shanghai_tech_part_a_train.list", train=True)
    # create the validation dataset
    val_set = CustomDataset("shanghai_tech_part_a_test.list", train=False)

    return train_set, val_set
