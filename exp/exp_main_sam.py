"""
exp_main_sam.py
===============
Drop-in replacement for ``PatchTST_supervised/exp/exp_main.py`` that adds:

  * Sharpness-Aware Minimization (SAM) as an outer optimizer.
    Toggled by ``args.use_sam``. ``args.rho`` controls the perturbation
    radius; ``args.adaptive_sam`` switches to ASAM.

  * Live monitoring of channel-attention stable-rank and normalised entropy.
    Per-iter logging every ``args.monitor_attn_every`` iters (0 disables);
    plus a per-epoch summary.

  * PatchSAMformer registered as a valid model name.

Faithful to PatchTST's train/val/test loop in every other respect, so all the
existing dataloader, EarlyStopping, OneCycleLR ('TST' lradj), and result.txt
logging continue to behave identically.

NOTE on SAM + AMP: PyTorch's GradScaler does not interact cleanly with SAM's
two-pass step (a known limitation, see davda54/sam README). If both flags are
set we log a warning and silently disable AMP for that run.
"""

from __future__ import annotations

import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import Informer, Autoformer, Transformer, DLinear, Linear, NLinear, PatchTST
from models import PatchSAMformer                             # NEW
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric
from utils.sam import SAM, disable_running_stats, enable_running_stats   # NEW
from utils.attn_stats import compute_attn_stats, get_attention_module    # NEW

warnings.filterwarnings("ignore")


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)

        # ---- SAM + AMP safety ---------------------------------------- #
        if getattr(args, "use_sam", False) and getattr(args, "use_amp", False):
            print(">>> WARNING: SAM + AMP is unsupported here; disabling AMP.")
            args.use_amp = False

    # ------------------------------------------------------------------ #
    # Model / data / optimizer / criterion plumbing
    # ------------------------------------------------------------------ #

    def _build_model(self):
        model_dict = {
            "Autoformer": Autoformer,
            "Transformer": Transformer,
            "Informer": Informer,
            "DLinear": DLinear,
            "NLinear": NLinear,
            "Linear": Linear,
            "PatchTST": PatchTST,
            "PatchSAMformer": PatchSAMformer,                       # NEW
        }
        model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        """Returns either a plain Adam optimizer, or an SAM(Adam) wrapper."""
        if getattr(self.args, "use_sam", False):
            print(f">>> Using SAM (rho={self.args.rho}, adaptive={bool(self.args.adaptive_sam)})")
            return SAM(
                self.model.parameters(),
                base_optimizer=optim.Adam,
                rho=self.args.rho,
                adaptive=bool(self.args.adaptive_sam),
                lr=self.args.learning_rate,
            )
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    # ------------------------------------------------------------------ #
    # Forward helper (handles AMP vs not, decoder-style vs Linear/TST)
    # ------------------------------------------------------------------ #
    # Patch-based and Linear baselines take only x; encoder-decoder models take 4 args.
    _SIMPLE_MODELS = ("Linear", "DLinear", "NLinear", "PatchTST", "PatchSAMformer")

    def _forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark):
        if self.args.model in self._SIMPLE_MODELS:
            return self.model(batch_x)
        if getattr(self.args, "output_attention", False):
            return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
        return self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == "MS" else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                total_loss.append(criterion(outputs.detach().cpu(), batch_y.detach().cpu()).item())
        self.model.train()
        return float(np.average(total_loss))

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    def train(self, setting):
        train_data, train_loader = self._get_data(flag="train")
        vali_data,  vali_loader  = self._get_data(flag="val")
        test_data,  test_loader  = self._get_data(flag="test")

        path = os.path.join(self.args.checkpoints, setting)
        os.makedirs(path, exist_ok=True)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        use_sam = isinstance(model_optim, SAM)

        # PatchTST's 'TST' lradj uses OneCycleLR stepped per batch.
        # NOTE: OneCycleLR.step() should be called once per batch — that is
        # one "training step", regardless of whether SAM does two forwards.
        # We hold onto the *underlying* Adam to give to the scheduler if SAM is on,
        # since SAM exposes the same param_groups via .param_groups already.
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=model_optim if not use_sam else model_optim.base_optimizer,
            steps_per_epoch=train_steps,
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=self.args.learning_rate,
        )

        scaler = torch.cuda.amp.GradScaler() if self.args.use_amp else None

        monitor_every = int(getattr(self.args, "monitor_attn_every", 0))
        attn_module = get_attention_module(self.model)
        if monitor_every > 0 and attn_module is None:
            print(">>> NOTE: monitor_attn_every set but model has no channel_attn — disabling.")
            monitor_every = 0

        # Cache per-epoch attention stats
        epoch_rank_hist, epoch_ent_hist = [], []

        global_step = 0
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                global_step += 1

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # =========================== #
                # Step (SAM two-pass or vanilla)
                # =========================== #
                if use_sam:
                    # --- First pass: gradient at current weights ---
                    disable_running_stats(self.model)
                    model_optim.zero_grad()
                    outputs = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    f_dim = -1 if self.args.features == "MS" else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y_cut = batch_y[:, -self.args.pred_len:, f_dim:]
                    loss = criterion(outputs, batch_y_cut)
                    loss.backward()
                    model_optim.first_step(zero_grad=True)

                    # --- Second pass: gradient at perturbed weights ---
                    enable_running_stats(self.model)
                    outputs2 = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    outputs2 = outputs2[:, -self.args.pred_len:, f_dim:]
                    loss2 = criterion(outputs2, batch_y_cut)
                    loss2.backward()
                    model_optim.second_step(zero_grad=True)

                    train_loss.append(loss.item())  # log the un-perturbed loss
                else:
                    model_optim.zero_grad()
                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            outputs = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                            f_dim = -1 if self.args.features == "MS" else 0
                            outputs = outputs[:, -self.args.pred_len:, f_dim:]
                            batch_y_cut = batch_y[:, -self.args.pred_len:, f_dim:]
                            loss = criterion(outputs, batch_y_cut)
                        train_loss.append(loss.item())
                        scaler.scale(loss).backward()
                        scaler.step(model_optim)
                        scaler.update()
                    else:
                        outputs = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                        f_dim = -1 if self.args.features == "MS" else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y_cut = batch_y[:, -self.args.pred_len:, f_dim:]
                        loss = criterion(outputs, batch_y_cut)
                        train_loss.append(loss.item())
                        loss.backward()
                        model_optim.step()

                # =========================== #
                # Periodic logging
                # =========================== #
                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print("\tspeed: {:.4f}s/iter; left time: {:.4f}s".format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                # Attention monitoring (per iter)
                if monitor_every > 0 and attn_module is not None \
                        and attn_module.last_attn is not None \
                        and global_step % monitor_every == 0:
                    stats = compute_attn_stats(attn_module.last_attn)
                    print("\t[attn] step={0} stable_rank={1:.4f} entropy={2:.4f}".format(
                        global_step, stats["stable_rank"], stats["entropy"]))

                # OneCycleLR steps every batch when --lradj TST
                if self.args.lradj == "TST":
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            # ----------- end of epoch ----------- #
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss_mean = float(np.average(train_loss))
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            # Per-epoch attention summary (averaged over the last seen batches if available)
            if attn_module is not None and attn_module.last_attn is not None:
                stats = compute_attn_stats(attn_module.last_attn)
                epoch_rank_hist.append(stats["stable_rank"])
                epoch_ent_hist.append(stats["entropy"])
                print("Epoch: {0}, Steps: {1} | Train: {2:.7f} Vali: {3:.7f} Test: {4:.7f} | "
                      "attn_rank={5:.4f} attn_entropy={6:.4f}".format(
                          epoch + 1, train_steps, train_loss_mean, vali_loss, test_loss,
                          stats["stable_rank"], stats["entropy"]))
            else:
                print("Epoch: {0}, Steps: {1} | Train: {2:.7f} Vali: {3:.7f} Test: {4:.7f}".format(
                    epoch + 1, train_steps, train_loss_mean, vali_loss, test_loss))

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != "TST":
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            else:
                print("Updating learning rate to {}".format(scheduler.get_last_lr()[0]))

        # ----------- load best weights and return ----------- #
        best_model_path = os.path.join(path, "checkpoint.pth")
        self.model.load_state_dict(torch.load(best_model_path))

        # Persist the attention-stats history alongside the checkpoint
        if epoch_rank_hist:
            np.savez(
                os.path.join(path, "attn_stats.npz"),
                stable_rank=np.array(epoch_rank_hist),
                entropy=np.array(epoch_ent_hist),
            )

        return self.model

    # ------------------------------------------------------------------ #
    # Test (unchanged from upstream, modulo _forward dispatch)
    # ------------------------------------------------------------------ #
    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag="test")
        if test:
            print("loading model")
            self.model.load_state_dict(
                torch.load(os.path.join("./checkpoints/" + setting, "checkpoint.pth"))
            )

        preds, trues, inputx = [], [], []
        folder_path = "./test_results/" + setting + "/"
        os.makedirs(folder_path, exist_ok=True)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self._forward(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == "MS" else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()
                preds.append(pred); trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())

                if i % 20 == 0:
                    inp = batch_x.detach().cpu().numpy()
                    gt = np.concatenate((inp[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((inp[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + ".pdf"))

                if self.args.test_flop:
                    test_params_flop((batch_x.shape[1], batch_x.shape[2]))
                    exit()

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)

        folder_path = "./results/" + setting + "/"
        os.makedirs(folder_path, exist_ok=True)

        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        print("mse:{}, mae:{}, rse:{}".format(mse, mae, rse))

        with open("result.txt", "a") as f:
            f.write(setting + " \n")
            f.write("mse:{}, mae:{}, rse:{}".format(mse, mae, rse))
            f.write("\n\n")

        np.save(folder_path + "pred.npy", preds)
        return
