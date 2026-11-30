import torch
import torch.distributed as dist

def resize_by_block(image, block_size=128):
    pass
    

def pad_by_block(image):
    c, h, w = image.shape

    # Calculate new height and width padded to blocks of 128
    new_h = ((h - 1) // 128 + 1) * 128
    new_w = ((w - 1) // 128 + 1) * 128

    # Create a padded tensor of shape [C, new_h, new_w]
    new_img = torch.zeros((c, new_h, new_w), dtype=image.dtype, device=image.device)
    new_img[:, :h, :w].copy_(image)

    return new_img

def collate_fn(batch):
    # re-organize the batch
    new_batch = [[], []] #tuple containg list of images and list of points
    for b in batch:
        imgs, points = b
        for img, point in zip(imgs, points):
            new_batch[0].append(img)
            new_batch[1].append(point)
    return (torch.stack(new_batch[0], dim=0), tuple(new_batch[1]))


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()