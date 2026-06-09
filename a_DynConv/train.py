import argparse
import os
import sys
import timeit
import os.path as osp
import random
from math import ceil

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pickle
import scipy.misc
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn import metrics
from tensorboardX import SummaryWriter
from torch.utils import data

# keep original import style, but add robust paths for Kaggle
sys.path.append("..")
sys.path.append("/kaggle/working")
sys.path.append(os.path.dirname(__file__))

from engine import Engine
from loss_functions import loss
from MOTSDataset import MOTSDataSet, my_collate
from unet3D_DynConv882 import UNet3D

try:
    from apex import amp
    from apex.parallel import convert_syncbn_model
except ImportError:
    amp = None
    convert_syncbn_model = None

start = timeit.default_timer()


def str2bool(v):
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_float_list(v, expected_len=None):
    values = [float(x.strip()) for x in v.split(",") if x.strip() != ""]
    if expected_len is not None and len(values) != expected_len:
        raise argparse.ArgumentTypeError(
            "Expected {} comma-separated values, got {}".format(expected_len, len(values))
        )
    return values


def get_arguments():
    parser = argparse.ArgumentParser(description="unet3D_DynConv882")

    parser.add_argument("--data_dir", type=str, default="../dataset/")
    parser.add_argument("--train_list", type=str, default="list/MOTS/MOTS_train.txt")
    parser.add_argument("--val_list", type=str, default="list/MOTS/xx.txt")
    parser.add_argument("--snapshot_dir", type=str, default="snapshots/fold1/")
    parser.add_argument("--reload_path", type=str, default="snapshots/fold1/xx.pth")
    parser.add_argument("--reload_from_checkpoint", type=str2bool, default=False)
    parser.add_argument("--reload_optimizer", type=str2bool, default=True)
    parser.add_argument("--override_lr", type=str2bool, default=False)

    parser.add_argument("--input_size", type=str, default="64,192,192")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=0)

    parser.add_argument("--FP16", type=str2bool, default=False)
    parser.add_argument("--cuda", "--CUDA", type=int, default=None)

    parser.add_argument("--num_epochs", type=int, default=500)
    parser.add_argument("--itrs_each_epoch", type=int, default=250)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--start_epoch", type=int, default=0)
    parser.add_argument("--val_pred_every", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--weight_std", type=str2bool, default=True)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--power", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0005)

    parser.add_argument("--ignore_label", type=int, default=255)
    parser.add_argument("--is_training", action="store_true")
    parser.add_argument("--random_mirror", type=str2bool, default=True)
    parser.add_argument("--random_scale", type=str2bool, default=True)
    parser.add_argument("--random_seed", type=int, default=1234)
    parser.add_argument("--gpu", type=str, default="None")

    # Short-run imbalance controls. They keep the DoDNet architecture intact,
    # but expose small tumors more often and make tumor errors count more.
    parser.add_argument("--tumor_crop_prob", type=float, default=0.6)
    parser.add_argument("--use_task_sampler", type=str2bool, default=True)
    parser.add_argument("--task_sampling_weights", type=str, default="1,1.2,4,5,4,4,1")
    parser.add_argument("--loss_channel_weights", type=str, default="1,2.5")
    return parser


def lr_poly(base_lr, itr, max_itr, power):
    return base_lr * ((1 - float(itr) / max_itr) ** power)


def adjust_learning_rate(optimizer, i_iter, lr, num_steps, power):
    lr = lr_poly(lr, i_iter, num_steps, power)
    optimizer.param_groups[0]["lr"] = lr
    return lr


def _load_checkpoint_flexible(model, ckpt_path):
    print("loading from checkpoint:", ckpt_path)
    state = torch.load(ckpt_path, map_location=torch.device("cpu"))

    if isinstance(state, dict) and "model" in state:
        state = state["model"]

    model_state = model.state_dict()
    fixed = {}
    for k, v in state.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk in model_state:
            fixed[nk] = v

    model_state.update(fixed)
    model.load_state_dict(model_state, strict=True)
    print("Checkpoint loaded (flexible key match).")


def main():
    parser = get_arguments()
    print(parser)

    with Engine(custom_parser=parser) as engine:
        args = parser.parse_args()

        # torchrun compatibility
        if "LOCAL_RANK" in os.environ:
            args.local_rank = int(os.environ["LOCAL_RANK"])

        # CUDA selection
        if args.cuda is not None:
            if args.num_gpus > 1:
                raise RuntimeError("--CUDA is only supported for single-GPU runs.")
            if args.cuda < 0:
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
                use_cuda = False
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda)
                use_cuda = torch.cuda.is_available()
        else:
            if args.gpu != "None":
                os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
            use_cuda = torch.cuda.is_available()

        if args.num_gpus > 1 and not use_cuda:
            raise RuntimeError("num_gpus > 1 requires CUDA, but CUDA is not available.")

        if args.num_gpus > 1 and use_cuda:
            torch.cuda.set_device(args.local_rank)

        # Ensure snapshot dir exists before SummaryWriter
        os.makedirs(args.snapshot_dir, exist_ok=True)

        # Only rank 0 creates TensorBoard writer (avoid race/FileExistsError)
        writer = SummaryWriter(args.snapshot_dir) if args.local_rank == 0 else None

        d, h, w = map(int, args.input_size.split(","))
        input_size = (d, h, w)

        cudnn.benchmark = bool(use_cuda)
        seed = args.random_seed
        if engine.distributed:
            seed = args.local_rank
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if use_cuda:
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        model = UNet3D(num_classes=args.num_classes, weight_std=args.weight_std)
        model.train()

        if use_cuda and args.num_gpus <= 1:
            device = torch.device("cuda:0")
        else:
            device = torch.device("cuda:{}".format(args.local_rank) if use_cuda else "cpu")
        model.to(device)

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.learning_rate,
            momentum=args.momentum,
            weight_decay=args.weight_decay
        )
        if args.FP16:
            if amp is None:
                raise ImportError("Apex is not installed but --FP16 True was set.")
            print("Note: Using FP16 during training************")
            model, optimizer = amp.initialize(model, optimizer, opt_level="O1")

        if args.num_gpus > 1:
            model = engine.data_parallel(model)

        if args.reload_from_checkpoint:
            if os.path.exists(args.reload_path):
                if args.FP16:
                    checkpoint = torch.load(args.reload_path, map_location=torch.device("cpu"))
                    ckpt_model = checkpoint["model"] if "model" in checkpoint else checkpoint
                    model.load_state_dict(ckpt_model, strict=True)
                    if "optimizer" in checkpoint:
                        optimizer.load_state_dict(checkpoint["optimizer"])
                    if "amp" in checkpoint and amp is not None:
                        amp.load_state_dict(checkpoint["amp"])
                else:
                    checkpoint = torch.load(args.reload_path, map_location="cpu")

                    if isinstance(checkpoint, dict) and "model" in checkpoint:
                        model.load_state_dict(checkpoint["model"], strict=True)

                        if args.reload_optimizer and "optimizer" in checkpoint:
                            optimizer.load_state_dict(checkpoint["optimizer"])
                            print("Optimizer loaded.")

                            if args.override_lr:
                                # 👉 dùng LR truyền vào
                                for param_group in optimizer.param_groups:
                                    param_group["lr"] = args.learning_rate
                                print("LR overridden by argument:", args.learning_rate)
                            else:
                                # 👉 dùng LR từ checkpoint
                                args.learning_rate = optimizer.param_groups[0]["lr"]
                                print("LR loaded from checkpoint:", args.learning_rate)
                        else:
                            print("Optimizer not loaded; using a fresh optimizer.")
                        # args.learning_rate = optimizer.param_groups[0]["lr"]
                        # print("Base LR reset to:", args.learning_rate)
                        if "epoch" in checkpoint:
                            if args.start_epoch == 0:
                                print("Start from epoch 0 (pretrained weight init).")
                            else:
                                args.start_epoch = checkpoint["epoch"] + 1
                                print("Resume from epoch:", args.start_epoch)

                    else:
                        _load_checkpoint_flexible(model, args.reload_path)
            else:
                print("File does not exist:", args.reload_path)

        channel_weights = parse_float_list(args.loss_channel_weights, args.num_classes)
        loss_seg_DICE = loss.DiceLoss4MOTS(num_classes=args.num_classes, weight=channel_weights).to(device)
        loss_seg_CE = loss.CELoss4MOTS(
            num_classes=args.num_classes,
            ignore_index=255,
            weight=channel_weights
        ).to(device)

        dataset = MOTSDataSet(
            args.data_dir,
            args.train_list,
            max_iters=args.itrs_each_epoch * args.batch_size,
            crop_size=input_size,
            scale=args.random_scale,
            mirror=args.random_mirror,
            tumor_crop_prob=args.tumor_crop_prob,
        )

        sampler = None
        if args.use_task_sampler and not engine.distributed:
            task_weights = parse_float_list(args.task_sampling_weights, 7)
            sample_weights = [
                task_weights[dataset.files[i % len(dataset.files)]["task_id"]]
                for i in range(len(dataset))
            ]
            sampler = torch.utils.data.WeightedRandomSampler(
                sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            if args.local_rank == 0:
                print("Using task sampler weights:", task_weights)

        trainloader, train_sampler = engine.get_train_loader(
            dataset,
            sampler=sampler,
            collate_fn=my_collate,
        )

        for epoch in range(args.num_epochs):
            if epoch < args.start_epoch:
                continue

            if engine.distributed:
                train_sampler.set_epoch(epoch)

            epoch_loss = []
            max_iter = args.num_epochs * len(trainloader)

            for itr, batch in enumerate(trainloader):
                global_iter = epoch * len(trainloader) + itr

                lr = adjust_learning_rate(
                    optimizer,
                    global_iter,
                    args.learning_rate,
                    max_iter,
                    args.power
                )

                images = torch.from_numpy(batch["image"]).to(device)
                labels = torch.from_numpy(batch["label"]).to(device)
                task_ids = torch.from_numpy(batch["task_id"]).long().to(device)

                optimizer.zero_grad()
                preds = model(images, task_ids)

                term_seg_dice = loss_seg_DICE(preds, labels)
                term_seg_bce = loss_seg_CE(preds, labels)
                term_all = term_seg_dice + term_seg_bce

                reduce_dice = engine.all_reduce_tensor(term_seg_dice)
                reduce_bce = engine.all_reduce_tensor(term_seg_bce)
                reduce_all = engine.all_reduce_tensor(term_all)

                if args.FP16:
                    with amp.scale_loss(term_all, optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    term_all.backward()

                optimizer.step()

                epoch_loss.append(float(reduce_all.detach()))

                if args.local_rank == 0:
                    print(
                        "Epoch {}: {}/{}, lr = {:.6e}, Dice = {:.4f}, BCE = {:.4f}, Sum = {:.4f}".format(
                            epoch,
                            itr,
                            len(trainloader),
                            optimizer.param_groups[0]["lr"],
                            reduce_dice.item(),
                            reduce_bce.item(),
                            reduce_all.item(),
                        )
                    )
            epoch_loss = np.mean(epoch_loss)

            if args.local_rank == 0:
                print(
                    "Epoch_sum {}: lr = {:.4}, loss_Sum = {:.4}".format(
                        epoch, optimizer.param_groups[0]["lr"], epoch_loss.item()
                    )
                )
                if writer is not None:
                    writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)
                    writer.add_scalar("Train_loss", epoch_loss.item(), epoch)

            # keep original save policy
            if (epoch >= 0) and (args.local_rank == 0):
                print("save model ...")

                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch
                }

                if args.FP16 and amp is not None:
                    checkpoint["amp"] = amp.state_dict()

                torch.save(
                    checkpoint,
                    osp.join(
                        args.snapshot_dir,
                        "MOTS_DynConv_" + args.snapshot_dir.split("/")[-2] + "_e" + str(epoch) + ".pth",
                    ),
                )

            if (epoch >= args.num_epochs - 1) and (args.local_rank == 0):
                print("save final model ...")

                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch
                }

                if args.FP16 and amp is not None:
                    checkpoint["amp"] = amp.state_dict()

                torch.save(
                    checkpoint,
                    osp.join(
                        args.snapshot_dir,
                        "MOTS_DynConv_" + args.snapshot_dir.split("/")[-2] + "_final_e" + str(epoch) + ".pth",
                    ),
                )

                break

        if writer is not None:
            writer.close()

        end = timeit.default_timer()
        print(end - start, "seconds")


if __name__ == "__main__":
    main()

