import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ComputeLoss"]

import os
import matplotlib.pyplot as plt

class ComputeLoss:
    def __init__(
        self,
        model=None,
        autobalance=False,
        use_focal=True,
        gamma=2.0,
        alpha=0.25,
        scale_weights=(1.0, 1.0, 1.0),
        device=None,
        enable_amp_pred=False,
    ):
        """
        Args:
            use_focal (bool): use Focal Loss or not
            gamma (float): Focal Loss gamma parameter
            alpha (float): Focal Loss alpha parameter
            scale_weights (tuple): weights for each scale loss
        """
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if not device
            else device
        )
        self.MSEpos = nn.MSELoss()
        self.use_focal = use_focal
        self.gamma = gamma
        self.alpha = alpha
        self.scale_weights = scale_weights
        self.enable_amp_pred = enable_amp_pred
        h = {"obj_pw": 3.0}
        self.BCEobj = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([h["obj_pw"]], device=self.device)
        )
        self.autobalance = autobalance
        self.amp_phase_loss_weight = 1
        self.phase_loss_weight = 1
        self.amp_loss_weight = 1
        self.enable_relative_phase_loss = 0
        
    def __call__(self, p, target):
        """
        p: list of model outputs at different scales [(B,C,D,H,W), ...]
        target: list of length B, each item: list of 3 scales [ [idx,val], [idx,val], [idx,val] ]
        """
        lobj_total = torch.zeros(1, device=self.device)
        lpos_total = torch.zeros(1, device=self.device)
        lamp_total = torch.zeros(1, device=self.device)

        for i, pi in enumerate(p):
            weight = self.scale_weights[i] if i < len(self.scale_weights) else 1.0

            bt, idx_batch, off_batch, target_sample_len = self.build_target_vectorized(
                pi, target, scale_idx=i
            )

            # ---------- Objectness Loss ----------
            if self.use_focal:
                lobji = self.focal_loss(pi[:, 3], bt) * 1.0  # scale focal loss
            else:
                lobji = self.BCEobj(pi[:, 3], bt)

            lobj_total += weight * lobji

            # ---------- Position Loss ----------
            if idx_batch.numel() > 0:
                lposi = self.compute_pos_loss_vectorized(
                    pi, idx_batch, off_batch[:, 0:3]
                )
                lpos_total += weight * lposi

            # ---------- Amplitude & Phase Loss ----------
            if self.enable_amp_pred:
                lampi = self.compute_amp_phase_loss(pi, idx_batch, off_batch, target_sample_len) * self.amp_phase_loss_weight
                lamp_total += weight * lampi
        return (
            (lobj_total, lpos_total, torch.zeros_like(lpos_total, device=self.device))
            if not self.enable_amp_pred
            else (lobj_total, lpos_total, lamp_total)
        )

    # ✅ vectorized conf_mat generation
    def build_target_vectorized(self, p, targets, scale_idx):
        """
        generate objectness matrix, shape:(B,D,H,W), and return positive voxels' index and offset, concatenated for all batches
        """
        B, _, D, H, W = p.shape
        conf_mat = torch.zeros((B, D, H, W), dtype=p.dtype, device=self.device)

        # collect all indices and offsets
        batch_ids, all_idx, all_off = [], [], []
        target_sample_len = []
        for bs in range(B):
            idx_val = torch.tensor(
                targets[bs][scale_idx], dtype=p.dtype, device=self.device
            )
            if idx_val.numel() == 0:
                continue
            idx, off = (
                idx_val[0].long(),
                idx_val[1],
            )  # off: (N,3) if not enable_amp_pred else (N,5)
            idx = idx[:, :3]  # only keep first 3 dim for indexing
            conf_mat[bs, idx[:, 0], idx[:, 1], idx[:, 2]] = 1.0
            batch_ids.append(
                torch.full((idx.shape[0],), bs, device=self.device, dtype=torch.long)
            )
            all_idx.append(idx)
            all_off.append(off)
            target_sample_len.append(len(idx))
        if len(all_idx) == 0:
            return (
                conf_mat,
                torch.empty(0, 4, device=self.device, dtype=torch.long),
                torch.empty(0, 3, device=self.device),
                [],
            )

        # concatenate all batches' indices and offsets
        batch_ids = torch.cat(batch_ids)
        all_idx = torch.cat(all_idx)
        all_off = torch.cat(all_off)

        idx_batch = torch.cat([batch_ids[:, None], all_idx], dim=1)
        return conf_mat, idx_batch, all_off, target_sample_len

    # calc pos loss in a vectorized way
    def compute_pos_loss_vectorized(self, p, idx_batch, offset_batch):
        """
        idx_batch: (N,4) => batch, z, y, x
        offset_batch: (N,3)
        """
        # collect all positive voxel
        pred_xyz = p[
            idx_batch[:, 0], 0:3, idx_batch[:, 1], idx_batch[:, 2], idx_batch[:, 3]
        ]
        pred_xyz = pred_xyz.sigmoid() * 2 - 0.5

        # MSE loss
        diff = pred_xyz - offset_batch
        loss = (diff**2).mean()
        return loss

    def compute_amp_phase_loss(self, p, idx_batch, target_off, target_sample_len):
        """
        idx_batch: (N,4) -> batch,z,y,x
        target_off: (N,5) -> xyz + amp + phase
        """
        pred_amp = p[
            idx_batch[:, 0], 4, idx_batch[:, 1], idx_batch[:, 2], idx_batch[:, 3]
        ]
        if p.shape[1]==6 and self.enable_relative_phase_loss:
            pred_phase = p[
                idx_batch[:, 0], 5, idx_batch[:, 1], idx_batch[:, 2], idx_batch[:, 3]
            ]
            pred_phase = pred_phase.tanh() * torch.pi
            target_phase = target_off[:, 4]
            if self.enable_relative_phase_loss:
                losses = []
                start = 0
                for K in target_sample_len:
                    if K <= 1:   
                        start += K
                        continue
                    pp = pred_phase[start:start+K]      # (K,)
                    tp = target_phase[start:start+K]    # (K,)

                    tau_idx = idx_batch[start:start+K,3] + target_off[start:start+K,2]
                    f_0 = 28e9
                    bandwidth = 100e6
                    f_0 = f_0 - bandwidth/2
                    tp = tp - 2 * torch.pi * f_0 * tau_idx / bandwidth
                    pred_diff = (pp[:] - pp[0]) % (2*torch.pi)
                    pred_diff = torch.where(pred_diff > torch.pi, pred_diff - 2*torch.pi , pred_diff)
                    targ_diff = (tp[:] - tp[0]) % (2*torch.pi)
                    targ_diff = torch.where(targ_diff > torch.pi, targ_diff - 2*torch.pi , targ_diff)
                    delta = pred_diff - targ_diff      # (K,K) / (K,)
                    delta = torch.abs(delta)
                    delta = torch.where(delta > torch.pi, 2*torch.pi - delta, delta)
                    losses.append((delta ** 2).mean())
                    start += K

                if len(losses) == 0:
                    loss_phase = torch.tensor(0.0, device=p.device)
                else:
                    loss_phase = torch.stack(losses).mean() * self.phase_loss_weight

            else:
            # print(loss_amp)
                loss_phase = (torch.cos(pred_phase) - torch.cos(target_phase)) ** 2 + (
                            torch.sin(pred_phase) - torch.sin(target_phase)
                            ) ** 2

                loss_phase = loss_phase.mean() * self.phase_loss_weight
        else:
            loss_phase=torch.zeros(1,device=self.device)
        pred_amp = pred_amp.sigmoid() * 8 - 12
        
        # groundtruth
        target_amp = target_off[:, 3]
        # MSE
        loss_amp = ((pred_amp - target_amp) ** 2).mean() * self.amp_loss_weight
        return loss_amp + loss_phase
    
  
    def focal_loss(self, logits, targets, base_loss=None):
        prob = torch.sigmoid(logits)
        pt = torch.where(targets == 1, prob, 1 - prob)
        focal_weight = self.alpha * (1 - pt).pow(self.gamma)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        loss = (focal_weight * bce).mean()
        return loss
