#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import torch

from data.datasets.dataset_factory import build_dataset
from data.dataloaders.scene_loader import SceneLoader

from models.core.model_factory import build_model
from modules.losses.loss_factory import build_loss
from modules.optimizers.optimizer_factory import build_optimizer
from modules.schedulers.scheduler_factory import build_scheduler
from modules.preprocessors.preprocessor_factory import build_preprocessor

from training.trainer import Trainer


def build_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_path", type=str, required=True, help="Path to dataset")
    parser.add_argument("--dataset", type=str, default="trajzoo_dataset")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="val")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--obs_len", type=int, default=10)
    parser.add_argument("--pred_len", type=int, default=20)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)

    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_dir", type=str, default="checkpoints")

    parser.add_argument("--use_sensors_data", action="store_true")

    parser.add_argument("--model_name", type=str, default="lstm")
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--output_dim", type=int, default=None)

    parser.add_argument("--loss_name", type=str, default="mse")

    parser.add_argument("--optimizer_name", type=str, default="adam")
    parser.add_argument("--scheduler_name", type=str, default=None)

    return parser.parse_args()


def build_config(args):
    model_params = {
        "input_dim": 2,
        "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
    }

    if args.output_dim is not None:
        model_params["output_dim"] = args.output_dim

    cfg = {
        "model": {
            "name": args.model_name,
            "params": model_params,
        },
        "loss": {
            "name": args.loss_name,
            "params": {},
        },
        "preprocessor": {
            "name": "displacement",
            "params": {
                "obs_len": args.obs_len,
                "pred_len": args.pred_len,
            },
        },
        "postprocessor": {
            "name": "trajectory",
            "params": {
                "prediction_type": "displacement",
            },
        },
        "optimizer": {
            "name": args.optimizer_name,
            "params": {
                "lr": args.lr,
                "weight_decay": args.weight_decay,
            },
        },
        "scheduler": None,
        "training": {
            "epochs": args.epochs,
            "save_dir": args.save_dir,
            "device": args.device,
        },
        "data": {
            "dataset": args.dataset,
            "data_path": args.data_path,
            "train_split": args.train_split,
            "val_split": args.val_split,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "obs_len": args.obs_len,
            "pred_len": args.pred_len,
            "use_sensors_data": args.use_sensors_data,
        },
    }

    if args.scheduler_name is not None:
        if args.scheduler_name == "step_lr":
            cfg["scheduler"] = {
                "name": "step_lr",
                "params": {
                    "step_size": 10,
                    "gamma": 0.5,
                },
            }
        elif args.scheduler_name == "multistep_lr":
            cfg["scheduler"] = {
                "name": "multistep_lr",
                "params": {
                    "milestones": [10, 20],
                    "gamma": 0.5,
                },
            }
        elif args.scheduler_name == "cosine_annealing":
            cfg["scheduler"] = {
                "name": "cosine_annealing",
                "params": {
                    "T_max": args.epochs,
                },
            }
        else:
            raise ValueError(f"Unknown scheduler: {args.scheduler_name}")

    return cfg


if __name__ == "__main__":
    args = build_args()
    cfg = build_config(args)

    print("[train] building train dataset", flush=True)
    train_dataset = build_dataset({
        "name": args.dataset,
        "root": args.data_path,
        "split": args.train_split,
        "obs_len": args.obs_len,
        "pred_len": args.pred_len,
    })
    print(f"[train] train dataset samples={len(train_dataset)}", flush=True)

    print("[train] building validation dataset", flush=True)
    val_dataset = build_dataset({
        "name": args.dataset,
        "root": args.data_path,
        "split": args.val_split,
        "obs_len": args.obs_len,
        "pred_len": args.pred_len,
    })
    print(f"[train] validation dataset samples={len(val_dataset)}", flush=True)

    preprocessor = build_preprocessor(cfg["preprocessor"])

    print("[train] building dataloaders", flush=True)
    train_loader = SceneLoader(
        dataset=train_dataset,
        preprocessor=preprocessor,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        use_sensors_data=args.use_sensors_data,
    )

    val_loader = SceneLoader(
        dataset=val_dataset,
        preprocessor=preprocessor,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        use_sensors_data=args.use_sensors_data,
    )

    print("[train] building model and optimizer", flush=True)
    model = build_model(cfg["model"])
    criterion = build_loss(cfg["loss"])
    optimizer = build_optimizer(model.parameters(), cfg["optimizer"])
    scheduler = build_scheduler(optimizer, cfg["scheduler"])

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_cfg=cfg["training"],
        model_cfg=cfg["model"],
        preprocessor_cfg=cfg["preprocessor"],
        postprocessor_cfg=cfg["postprocessor"],
        loss_cfg=cfg["loss"],
        device=torch.device(cfg["training"]["device"]),
    )

    print("[train] starting training", flush=True)
    trainer.fit(train_loader, val_loader)
