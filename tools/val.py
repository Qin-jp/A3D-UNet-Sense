import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import torch
from tqdm import tqdm
import os
import json
import matplotlib.pyplot as plt
import numpy as np

from models.envnet import EnvNet3D
from dataset.dataset import create_scatterer_dataloader
from utils.loss import ComputeLoss
from utils.postprocess import (
    model_output_postprocess_with_amp,
    postprocess_for_clustering_with_amp,
    clustering_3d,
    restore_scatterers_from_targets,
)
from utils.ScatterLocator import locate_scatterers_in_real_world
from utils.metric import cal_metric_pos_amp
import warnings
import time
warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)


def add_noise_by_snr(CSI, SNR_dB):
    B = CSI.shape[0]
    signal_power = CSI.pow(2).reshape(B, -1).sum(dim=1)  # shape (B,)
    if isinstance(SNR_dB, (int, float)):
        SNR_dB = torch.full((B,), float(SNR_dB), device=CSI.device)
    N = CSI[0].numel()  
    noise_std = torch.sqrt(signal_power / (10 ** (SNR_dB / 10) * N))
    noise_std = noise_std.view(B, *([1] * (CSI.ndim - 1)))
    noise = torch.randn_like(CSI) * noise_std
    noisy_CSI = CSI + noise
    noise_power = noise.pow(2).reshape(B, -1).sum(dim=1)
    nmse = 10 * torch.log10(noise_power / signal_power + 1e-12)
    return noisy_CSI, nmse.mean()


# ==========================
# Load checkpoint
# ==========================
def load_checkpoint(model, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"❌ Checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(
        f"✅ Loaded checkpoint: {checkpoint_path} (epoch {checkpoint.get('epoch', '?')})"
    )
    return checkpoint.get("epoch", 0)


# ==========================
# Validation Loop
# ==========================

def validate_amp(model, dataloader, loss_fn, device, SNR_dB=float("inf")):
    model.eval()
    total_loss = 0.0
    total_obj_loss = 0.0
    total_pos_loss = 0.0
    total_amp_loss = 0.0
    num_batches = 0
    all_fscore, all_precision, all_rmse, all_amp_rmse = [], [], [], []
    loss_fn.use_focal = 1
    loss_fn.phase_loss_weight = 0
    loss_fn.amp_loss_weight = 0.2
    loss_fn.amp_phase_loss_weight = 1
    capacity_index = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating", ncols=100):
            CSI = batch["CSI"].to(device)
            targets = batch["GT"]
            scatter_pos_idx = batch["SPI"]
            scatter_pos = batch["scatter_pos"]
            scatter_idx_reconstruct = []
            amps_log_list_orig = []
            phase_list_orig = []
            Tx_pos = batch["Tx_pos"]
            Rx_pos = batch["Rx_pos"]

            noisy_CSI, _ = add_noise_by_snr(CSI, SNR_dB)

            preds = model(noisy_CSI)
            lobj, lpos, lamp = loss_fn(preds, targets)
            total_obj_loss += lobj.item()
            total_pos_loss += lpos.item()
            total_amp_loss += lamp.item()
            loss = lobj.item() + lpos.item() + lamp.item()
            total_loss += loss
            num_batches += 1

            for b in range(len(targets)):
                t = targets[b][0]
                scatter_idx_orig, complex_amps, amps_log_phase = (
                    restore_scatterers_from_targets(
                        t, num_row=64, num_col=64, left_num_delay=64, scaling_ratio=1
                    )
                )

                amp_log = amps_log_phase["amp_log"]
                amp_log = torch.tensor(amp_log, device=scatter_idx_orig.device)
                scatter_idx_orig = torch.tensor(scatter_idx_orig, device=scatter_idx_orig.device)
                if amp_log.dim() == 1:
                    amp_log = amp_log.unsqueeze(1)

                zero_pad = torch.zeros(
                    scatter_idx_orig.shape[0], 1,
                    device=scatter_idx_orig.device,
                    dtype=scatter_idx_orig.dtype
                )
                scatter_idx_with_amp = torch.cat(
                    [scatter_idx_orig, zero_pad, amp_log],
                    dim=1
                )

                scatter_idx_reconstruct.append(scatter_idx_with_amp)
                amps_log_list_orig.append(amp_log)
                phase_list_orig.append(amps_log_phase["phase"])

            scatter_pos_idx = scatter_idx_reconstruct
            time3 = time.time()
            # post process and calc metrics
            idx_pos_list, confi_list, amp_list, phase_list = (
                model_output_postprocess_with_amp(preds)
            )
            time31 = time.time()
            post_output = postprocess_for_clustering_with_amp(
                idx_pos_list, confi_list, amp_list, phase_list, conf_thres=0.4
            )
            preds = clustering_3d(post_output, dis_thres=1.5, max_nms=200)
           
            pred_scatter_pos = locate_scatterers_in_real_world(
                preds,
                Tx_pos,
                Rx_pos,
                Tx_orientations=None,
                num_row=64,
                num_col=64,
                delta_f=100e6 / 1024,
                num_subcarrier=1024,
                device=device,
            )
            original_scatter_pos = locate_scatterers_in_real_world(
                scatter_pos_idx,
                Tx_pos,
                Rx_pos,
                Tx_orientations=None,
                num_row=64,
                num_col=64,
                delta_f=100e6 / 1024,
                num_subcarrier=1024,
                device=device,
            )
            valid_original_pos = []
            for b in range(len(original_scatter_pos)):
                mask = ~torch.isnan(original_scatter_pos[b]).any(dim=1)
                valid_original_pos.append(original_scatter_pos[b][mask])
            valid_pred_pos = []
            for b in range(len(pred_scatter_pos)):
                mask = ~torch.isnan(pred_scatter_pos[b]).any(dim=1)
                valid_pred_pos.append(pred_scatter_pos[b][mask])
            # valid_pos is a list with "batch" length, every element shape: (valid scatterers num, 3)

            for gt_pos, pred_pos in zip(valid_original_pos, valid_pred_pos):
                if gt_pos.numel() == 0 or pred_pos.numel() == 0:
                    continue
                metrics = cal_metric_pos_amp(gt_pos, pred_pos, detect_thres=2.0**2)
                all_fscore.append(metrics["F-score"])
                all_precision.append(metrics["PD (Precision)"])
                all_rmse.append(metrics["RMSE"])
                all_amp_rmse.append(metrics["Intensity RMSE"])

    avg_loss = total_loss / num_batches
    avg_obj_loss = total_obj_loss / num_batches
    avg_pos_loss = total_pos_loss / num_batches
    avg_metrics = {
        "F-score": np.mean(all_fscore) if all_fscore else 0.0,
        "PD (Precision)": np.mean(all_precision) if all_precision else 0.0,
        "RMSE": np.mean(all_rmse) if all_rmse else 0.0,
        "Intensity RMSE": np.mean(all_amp_rmse) if all_amp_rmse else 0.0,
    }
    print(
        f"\n✅ Validation finished. Avg Loss = {avg_loss:.6f}, Avg Pos Loss = {avg_pos_loss}, Avg Obj Loss = {avg_obj_loss}"
    )
    print(f"Avg Metric = ", avg_metrics)
    return avg_loss, avg_metrics


# ==========================
# Entry Point
# ==========================
def main(
    hidden_width=5,
    factorization=True,
    factorization_num=3,
    use_pointcloud_pred=False,
    anchor_num=1,
    enable_amp_pred=False,
    max_manhattan_dist=2,
    threshold=0.5,
    checkpoint_path=None,
    use_train_loader=False,
    val_batch_size=8,
    num_workers=4,
    val_only=True,
    use_focal=False,
    val_datafilenames=None,
):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    SNR_dB_list = [-15,-10, -5,0, 5,10, 15,]

    # --- load model ---
    model = EnvNet3D(
        hidden_width=hidden_width,
        factorization=factorization,
        factorization_num=factorization_num,
        use_pointcloud_pred=use_pointcloud_pred,
        anchor_num=anchor_num,
        enable_amp_pred=enable_amp_pred,
    ).to(device)
    if os.path.exists(checkpoint_path):
        load_checkpoint(model, checkpoint_path, device)
    else:
        print("⚠️ No checkpoint found, using randomly initialized model.")

    use_train_loader = False
    # --- create val DataLoader ---
    if use_train_loader:
        [val_loader, _, _] = create_scatterer_dataloader(
            "/home/newspace/jingpeng/3DCSIYOLO/data",
            batch_size=32,
            num_workers=4,
            device=device,
            val_only=False,
        )
    else:
        [val_loader] = create_scatterer_dataloader(
            "/home/newspace/jingpeng/3DCSIYOLO/data",
            batch_size=val_batch_size,
            num_workers=num_workers,
            device=device,
            val_only=val_only,
            datafilenames=val_datafilenames,
        )

    # --- select correct loss func and validate func---

    loss_fn = ComputeLoss(
        model,
        use_focal=use_focal,
        enable_amp_pred=enable_amp_pred,
        device=device,
    )
    for SNR in SNR_dB_list:
        validate_amp(model, val_loader, loss_fn, device, SNR)
    print("---------------------")


def plot_train_val_loss(log_path, save_dir=None):
    """
    load and plot train / val loss curve in log
    """
    if not os.path.exists(log_path):
        raise FileNotFoundError(f"❌ No such file: {log_path}")

    logs = torch.load(log_path, map_location="cpu")

    train_losses = np.array(logs.get("train_losses", []))
    val_losses = np.array(logs.get("val_losses", []))

    if len(train_losses) == 0 or len(val_losses) == 0:
        raise ValueError("⚠️ no train_losses or val_losses data")

    epochs = np.arange(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss", marker="o", markersize=3)
    plt.plot(epochs, val_losses, label="Val Loss", marker="s", markersize=3)
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (log scale)")
    plt.title("Training and Validation Loss (Log Scale)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.6)

    if save_dir is None:
        save_dir = os.path.dirname(log_path)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "loss_curve_log.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ save log-loss curve to: {save_path}")

    return train_losses, val_losses


if __name__ == "__main__":
    with open("./configs/val_config.json", "r") as f:
        val_config = json.load(f)
    val_exp_dir = val_config["val"]["val_exp_dir"]
    with open(val_exp_dir + "/train_config.json", "r") as f:
        train_config = json.load(f)
    if val_config["plot"]["enable_plot"]:
        plot_train_val_loss(val_config["plot"]["log_path"])

    import sys

    #log_file = open("tools/log.txt", "a", encoding="utf-8")
    # redirect stdout to log file
    #sys.stdout = log_file

    main(
        hidden_width=train_config["envnet"]["hidden_width"],
        factorization=train_config["envnet"]["factorization"],
        factorization_num=train_config["envnet"]["factorization_num"],
        use_pointcloud_pred=train_config["envnet"]["use_pointcloud_pred"],
        anchor_num=train_config["envnet"]["anchor_num"],
        enable_amp_pred=train_config["envnet"]["enable_amp_pred"],
        max_manhattan_dist=val_config["val"]["max_manhattan_dist"],
        threshold=val_config["val"]["threshold"],
        checkpoint_path=val_config["val"]["checkpoint_path"],
        use_train_loader=val_config["val"]["use_train_loader"],
        val_batch_size=val_config["val"]["val_batch_size"],
        num_workers=val_config["val"]["num_workers"],
        val_only=val_config["val"]["val_only"],
        use_focal=val_config["val_loss"]["use_focal"],
        val_datafilenames=val_config["val"]["val_datafilenames"],
    )
