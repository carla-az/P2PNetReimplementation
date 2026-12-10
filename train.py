import torch
import numpy as np
import random
import time
from torch.utils.data import DataLoader, DistributedSampler
from tensorboardX import SummaryWriter
import os
from pathlib import Path

from misc import collate_fn
from model import build
from dataset_loader import loading_data
from engine import train_one_epoch, inference, vis_gt

LR=1e-4
LR_BACKBONE=1e-5

LR_DROP=400
GAMMA=0.9

BATCH_SIZE=8

ROW=4
LINE=2
POINT_LOSS=0.0002
LOSS_CE=1
SET_COST_CLASS=1
SET_COST_POINT=0.05
POS_WEIGHT=0.72
FL_GAMMA=1.5
WEIGHT_REGRESSION=8

EPOCHS=2500
EVAL_FREQ=5

CLIP_MAX_NORM=0.1


Path("./img/gt").mkdir(parents=True, exist_ok=True)
if not Path("./log.txt"):
    with open("./log.txt", "w") as _:
        pass


RUN_ID=(sorted([int(dir) for dir in os.listdir("./runs")])[-1] if os.listdir("./runs") else 0)+1

Path("./ckpt/{}".format(RUN_ID)).mkdir(parents=True, exist_ok=True)
CKPT_LATEST_PATH=os.path.join("./ckpt", str(RUN_ID), "latest.pth")
CKPT_BEST_PATH=os.path.join("./ckpt", str(RUN_ID), "best.pth")
Path("./runs/{}".format(RUN_ID)).mkdir(parents=True, exist_ok=True)
Path("./img/{}".format(RUN_ID)).mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

model_args={"lr": LR,
            "lr_backbone": LR_BACKBONE,
            "lr_drop": LR_DROP,
            "gamma": GAMMA,
            "batch_size": BATCH_SIZE,
            "row": ROW,
            "line": LINE,
            "point_loss_coef": POINT_LOSS,
            "ce_loss_coef": LOSS_CE,
            "set_cost_class": SET_COST_CLASS,
            "set_cost_point": SET_COST_POINT,
            "pos_weight": POS_WEIGHT,
            "FL_gamma": FL_GAMMA,
            "clip_max_norm": CLIP_MAX_NORM,
            "weight_regression": WEIGHT_REGRESSION}

model, criterion = build(model_args, training=True)
device = torch.device('cuda')
model.to(device)
criterion.to(device)

seperateLearingRates=[{"params": [param for name,param in model.named_parameters() if "backbone" not in name and param.requires_grad]}, #grab all param with backprop that aren't in the backbone
                      {"params": [param for name,param in model.named_parameters() if "backbone" in name and param.requires_grad], #grab all param with backprop in the backbone
                       "lr": LR_BACKBONE,}] #set lr for params in backbone so it doesn't use the default

optm=torch.optim.Adam(seperateLearingRates, lr=LR)
lr_scheduler=torch.optim.lr_scheduler.StepLR(optm, LR_DROP, gamma=GAMMA)

train, val=loading_data("data_train.list", "data_test.list")
#train, val=loading_data()

sampler_train=torch.utils.data.RandomSampler(train)
sampler_val=torch.utils.data.SequentialSampler(val)

batch_sampler=torch.utils.data.BatchSampler(sampler_train, BATCH_SIZE, drop_last=True)

data_loader_train=DataLoader(train, batch_sampler=batch_sampler, collate_fn=collate_fn)

data_loader_val = DataLoader(val,sampler=sampler_val, collate_fn=collate_fn)

#vis_gt(data_loader_val, "img/gt") #visualize the ground truth points for the validation set

bestMAE=float('inf')
bestMSE=float('inf')
bestMAE_eval=0
bestMSE_eval=0
tensorboardWriter=SummaryWriter(os.path.join("./runs", str(RUN_ID)))
with open("./log.txt", "a") as file:
    file.write("Run {}, parameters {}\n".format(RUN_ID, model_args))
print("Start training")

start_time=time.time()

for epoch in range(1, EPOCHS+1):
    t1=time.time()
    stat=train_one_epoch(model, criterion, data_loader_train, optm, device, CLIP_MAX_NORM)

    tensorboardWriter.add_scalar("loss", stat["loss"], epoch)
    tensorboardWriter.add_scalar("loss_ce", stat["loss_ce"], epoch)
    tensorboardWriter.add_scalar("loss_points", stat["loss_points"], epoch)

    t2=time.time()

    print(f"Ep {epoch} - LR {optm.param_groups[0]['lr']} - Loss {stat["loss"]:.4f} - LossCE {stat["loss_ce"]:.4f} - LossPoints {stat["loss_points"]:.4f} - Time {t2-t1:.2f}s")

    lr_scheduler.step()

    torch.save(model.state_dict(), CKPT_LATEST_PATH)

    if epoch % EVAL_FREQ == 0:
        num_eval=epoch//EVAL_FREQ
        t1=time.time()
        result=inference(model, data_loader_val, device)
        t2=time.time()
        tensorboardWriter.add_scalar("mae", result[0], num_eval)
        tensorboardWriter.add_scalar("mse", result[1], num_eval)
        tensorboardWriter.add_scalar("me", result[2], num_eval)
        if(result[0]<bestMAE):
            bestMAE=result[0]
            bestMAE_eval=num_eval
            torch.save(model.state_dict(), CKPT_BEST_PATH)
        if(result[1]<bestMSE):
            bestMSE=result[1]
            bestMSE_eval=num_eval

        print("============================================TEST============================================")
        print(f"MAE {result[0]:.4f} - MSE {result[1]:.4f} - ME {result[2]:.4f} - Time {t2-t1:.2f}s - Best MAE {bestMAE:.4f}({bestMAE_eval}) - Best MSE {bestMSE:.4f}({bestMSE_eval})")
        print("============================================TEST============================================")

print(f"Training complete in {start_time-time.time():.2f}s")

with open("./log.txt", "a") as file:
    file.write("Best MAE {}({}) - Best MSE {}({})\n".format(bestMAE, bestMAE_eval, bestMSE, bestMSE_eval))