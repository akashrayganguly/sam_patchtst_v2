"""
run_longExp_sam.py
==================

Entry point for PatchSAMformer (and any other supervised baselines in the
PatchTST repo) with the SAM/σReparam/attention-monitoring additions.

This script is a sibling of the original ``run_longExp.py``; we leave that one
untouched. The only difference is that this one points at ``exp_main_sam``
(which knows how to do SAM steps) and exposes the new CLI flags.

Usage (PatchSAMformer + SAM on ETTh1, horizon 96):

    python -u run_longExp_sam.py \\
        --is_training 1 \\
        --root_path ./dataset/ --data_path ETTh1.csv \\
        --model_id ETTh1_336_96 --model PatchSAMformer --data ETTh1 \\
        --features M --seq_len 336 --pred_len 96 \\
        --enc_in 7 --d_model 16 --d_ff 128 \\
        --patch_len 16 --stride 8 \\
        --use_attention 1 --use_ffn 1 --sigma_reparam 1 \\
        --use_sam --rho 0.2 --monitor_attn_every 100 \\
        --train_epochs 150 --patience 20 --batch_size 128 --learning_rate 1e-4
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch

from exp.exp_main_sam import Exp_Main


def _parse_args():
    p = argparse.ArgumentParser(description="PatchSAMformer / PatchTST + SAM")

    # ---- Run control --------------------------------------------- #
    p.add_argument("--random_seed", type=int, default=2021)
    p.add_argument("--is_training", type=int, default=1)
    p.add_argument("--model_id", type=str, default="test")
    p.add_argument("--model", type=str, default="PatchSAMformer",
                   choices=["Autoformer", "Transformer", "Informer",
                            "DLinear", "NLinear", "Linear",
                            "PatchTST", "PatchSAMformer"])

    # ---- Data ---------------------------------------------------- #
    p.add_argument("--data", type=str, default="ETTh1")
    p.add_argument("--root_path", type=str, default="./dataset/")
    p.add_argument("--data_path", type=str, default="ETTh1.csv")
    p.add_argument("--features", type=str, default="M", choices=["M", "S", "MS"])
    p.add_argument("--target", type=str, default="OT")
    p.add_argument("--freq", type=str, default="h")
    p.add_argument("--checkpoints", type=str, default="./checkpoints/")

    # ---- Sequence lengths --------------------------------------- #
    p.add_argument("--seq_len",   type=int, default=336)
    p.add_argument("--label_len", type=int, default=48)
    p.add_argument("--pred_len",  type=int, default=96)

    # ---- Forecasting model dims (PatchTST-style) ---------------- #
    p.add_argument("--enc_in",  type=int, default=7)
    p.add_argument("--dec_in",  type=int, default=7)
    p.add_argument("--c_out",   type=int, default=7)
    p.add_argument("--d_model", type=int, default=16,
                   help="per-patch embedding dim d (PatchSAMformer); also d_model for vanilla PatchTST")
    p.add_argument("--n_heads", type=int, default=4,   help="(PatchTST only) num heads in temporal attn")
    p.add_argument("--e_layers", type=int, default=3,  help="(PatchTST only) num encoder layers")
    p.add_argument("--d_layers", type=int, default=1)
    p.add_argument("--d_ff",    type=int, default=128, help="FFN hidden dim (d_ff)")
    p.add_argument("--embed_type", type=int, default=0)
    p.add_argument("--embed", type=str, default="timeF")
    p.add_argument("--activation", type=str, default="gelu")
    p.add_argument("--output_attention", action="store_true", default=False)
    p.add_argument("--do_predict", action="store_true", default=False)

    # ---- Patching / RevIN / heads ------------------------------- #
    p.add_argument("--patch_len", type=int, default=16)
    p.add_argument("--stride",    type=int, default=8)
    p.add_argument("--padding_patch", type=str, default="end")
    p.add_argument("--revin",         type=int, default=1)
    p.add_argument("--affine",        type=int, default=0)
    p.add_argument("--subtract_last", type=int, default=0)
    p.add_argument("--decomposition", type=int, default=0)
    p.add_argument("--kernel_size",   type=int, default=25)
    p.add_argument("--individual",    type=int, default=0)

    # ---- Dropouts ------------------------------------------------- #
    p.add_argument("--dropout",      type=float, default=0.3)
    p.add_argument("--fc_dropout",   type=float, default=0.3)
    p.add_argument("--head_dropout", type=float, default=0.0)
    p.add_argument("--attn_dropout", type=float, default=0.0)

    # ---- PatchSAMformer additions ------------------------------- #
    p.add_argument("--use_attention", type=int, default=1, help="switch channel-attention block on/off")
    p.add_argument("--use_ffn",       type=int, default=1, help="switch per-token FFN on/off")
    p.add_argument("--sigma_reparam", type=int, default=1, help="σReparam on Q,K (recommended on for SAM)")
    p.add_argument("--n_heads_attn",  type=int, default=1, help="number of channel-attention heads")
    p.add_argument("--store_attn",    type=int, default=1, help="stash last attention matrix")
    p.add_argument("--monitor_attn_every", type=int, default=100,
                   help="log stable-rank + entropy every N iters (0 disables)")

    # ---- SAM ---------------------------------------------------- #
    p.add_argument("--use_sam",     action="store_true", default=False)
    p.add_argument("--rho",         type=float, default=0.2)
    p.add_argument("--adaptive_sam", action="store_true", default=False)

    # ---- Training schedule --------------------------------------- #
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--itr",         type=int, default=1)
    p.add_argument("--train_epochs", type=int, default=100)
    p.add_argument("--batch_size",  type=int, default=128)
    p.add_argument("--patience",    type=int, default=20)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--des",   type=str, default="Exp")
    p.add_argument("--loss",  type=str, default="mse")
    p.add_argument("--lradj", type=str, default="type3")
    p.add_argument("--pct_start", type=float, default=0.3)
    p.add_argument("--use_amp", action="store_true", default=False)

    # ---- Hardware ------------------------------------------------ #
    p.add_argument("--use_gpu",        type=bool, default=True)
    p.add_argument("--gpu",            type=int,  default=0)
    p.add_argument("--use_multi_gpu",  action="store_true", default=False)
    p.add_argument("--devices",        type=str,  default="0,1,2,3")
    p.add_argument("--test_flop",      action="store_true", default=False)

    return p.parse_args()


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def main():
    args = _parse_args()
    _seed_all(args.random_seed)

    # GPU bookkeeping (mirror upstream)
    args.use_gpu = args.use_gpu and torch.cuda.is_available()
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        device_ids = args.devices.split(",")
        args.device_ids = [int(i) for i in device_ids]
        args.gpu = args.device_ids[0]

    print("Args in experiment:")
    for k, v in sorted(vars(args).items()):
        print(f"  {k}: {v}")

    Exp = Exp_Main

    for ii in range(args.itr):
        setting = "{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_dff{}_pat{}_st{}_attn{}_ffn{}_sr{}_sam{}_rho{}_{}_{}".format(
            args.model_id, args.model, args.data,
            args.features, args.seq_len, args.label_len, args.pred_len,
            args.d_model, args.d_ff, args.patch_len, args.stride,
            args.use_attention, args.use_ffn, args.sigma_reparam,
            int(args.use_sam), args.rho,
            args.des, ii,
        )

        exp = Exp(args)
        if args.is_training:
            print(f">>>>>>>> start training : {setting} <<<<<<<<<<")
            exp.train(setting)

            print(f">>>>>>>> testing       : {setting} <<<<<<<<<<")
            exp.test(setting)
        else:
            print(f">>>>>>>> testing-only  : {setting} <<<<<<<<<<")
            exp.test(setting, test=1)

        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
