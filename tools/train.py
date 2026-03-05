import os
import json
import shutil
import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
from models.envnet import EnvNet3D
from dataset.dataset import create_scatterer_dataloader
from utils.loss import ComputeLoss

import warnings

warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)
TQDM_BAR_FORMAT = "{l_bar}{bar:10}{r_bar}"  # tqdm bar format
# ------------------------
# Checkpoint Tool func
# ------------------------
def save_checkpoint(epoch, model, optimizer, loss, checkpoint_dir):
    """save checkpoint & optimizer state"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}.pth")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        },
        checkpoint_path,
    )
    torch.save(
        {"last_checkpoint": checkpoint_path}, os.path.join(checkpoint_dir, "latest.pth")
    )
    print(f"✅ Checkpoint saved to {checkpoint_path}")


def load_checkpoint(model, optimizer, checkpoint_dir, device):
    """load latest checkpoint if possible"""
    latest_path = os.path.join(checkpoint_dir, "latest.pth")
    if not os.path.exists(latest_path):
        print("No previous checkpoint found, starting from scratch.")
        return 0

    last_info = torch.load(latest_path, map_location=device)
    checkpoint_path = last_info["last_checkpoint"]
    if not os.path.exists(checkpoint_path):
        print("Latest checkpoint file missing, starting fresh.")
        return 0

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]
    print(f"🔁 Resumed from checkpoint: {checkpoint_path} (epoch {start_epoch})")
    return start_epoch


def add_noise(CSI, noise_ratio_max):
    B = CSI.shape[0]
    dims = CSI.numel() // B  
    ratio = torch.rand(B, device=CSI.device) * noise_ratio_max
    signal_power = CSI.pow(2).reshape(B, -1).sum(dim=1)  # [B]
    noise_energy = ratio * signal_power
    noise_std = torch.sqrt(noise_energy / dims)  # [B]
    noise = torch.randn_like(CSI) * noise_std.view(B, *([1] * (CSI.ndim - 1)))
    noisy_CSI = CSI + noise
    nmse = 10 * torch.log10(noise_energy / (signal_power + 1e-12) + 1e-12)
    return noisy_CSI, nmse.mean()


# ------------------------
# train func
# ------------------------
def train_model(
    model,
    train_loader,
    val_loader,
    loss_fn,
    device,
    lr=1e-4,
    epochs=10,
    checkpoint_dir="./checkpoints",
    resume=False,
    save_interval=10,
    weight_decay=1e-4,
    config=None
):
    """main train loop: support resume、lr schedule、best model save、log save & plot"""
    model = model.to(device)

    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.8, patience=5, verbose=True
    )
    start_epoch = 0
    if resume:
        start_epoch = load_checkpoint(model, optimizer, checkpoint_dir, device)
    # ---------- log ----------
    train_losses, val_losses, lrs = [], [], []
    best_val_loss = float("inf")

    log_path = os.path.join(checkpoint_dir, "train_log.pt")
    if resume and os.path.exists(log_path):
        logs = torch.load(log_path)
        train_losses = logs.get("train_losses", [])
        val_losses = logs.get("val_losses", [])
        lrs = logs.get("lrs", [])
        best_val_loss = logs.get("best_val_loss", float("inf"))
        print(f"📈 Resumed logs with {len(train_losses)} recorded epochs.")

  
    noise_func = lambda epoch: epoch / epochs * config["train"].get("noise_bound",0)
    for epoch in range(start_epoch, epochs):
        # ===== Stage control =====
        if epoch <= 100:
            loss_fn.enable_amp_pred = True
            loss_fn.amp_phase_loss_weight = 0
            loss_fn.phase_loss_weight = 0
            loss_fn.amp_loss_weight = 0
        else:
            loss_fn.enable_amp_pred = True
            loss_fn.amp_phase_loss_weight = 1
            loss_fn.phase_loss_weight = 0.2
            loss_fn.amp_loss_weight = 0.2

        if epoch == 101:
            print("🔄 Resetting validation best loss for stage 2")
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.8, patience=5, verbose=True
            )
            best_val_loss = float('inf')


        # ============ Train Loop ============
        model.train()
        total_loss = 0.0
        num_batches = 0

        # ---------- YOLO-style progress bar ----------
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), bar_format=TQDM_BAR_FORMAT)

        # ---------- optimizer parameters ----------
        last_opt_step = -1
        accumulate = 2

        # ---------- noise std ----------
        noise_std_max = noise_func(epoch)

        for i, batch in pbar:
            ni = i + len(train_loader) * epoch
            CSI = batch["CSI"].to(device).float()
            GT = batch["GT"]
            batch_size = len(CSI)
            CSI, _ = add_noise(CSI, noise_std_max)

            # ---------- Forward ----------
            preds = model(CSI)

            res = loss_fn(preds, GT)
            loss = torch.stack(res).sum()
            loss_items = torch.tensor([res[0].item(), res[1].item(), res[2].item()], device=CSI.device)

            if torch.isnan(loss):
                print("⚠️ NaN loss detected, skipping batch")
                continue

            optimizer.zero_grad()
            loss.backward()

            # ---------- clip grad ----------
            if ni - last_opt_step >= accumulate:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                last_opt_step = ni

            # ---------- loss logging ----------
            if i == 0:
                mloss = loss_items
            else:
                mloss = (mloss * i + loss_items) / (i + 1)

            pbar.set_description(('%15s' * 1 + '%15.4g' * 4) %
                                (f'{epoch}/{epochs - 1}', mloss[0], mloss[1], mloss[2], CSI.shape[-1]))

            total_loss += loss.item()
            num_batches += 1

        mean_train_loss = total_loss / max(1, num_batches)


        # ============ Val Loop ============
        model.eval()
        val_total_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                CSI = batch["CSI"].to(device)
                GT = batch["GT"]
                preds = model(CSI)

                val_losses1 = loss_fn(preds, GT)
                val_loss = sum(v.item() for v in val_losses1)
                val_total_loss += val_loss
                val_batches += 1

        mean_val_loss = val_total_loss / max(1, val_batches)

        scheduler.step(mean_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch+1}/{epochs} | Train {mean_train_loss:.4f} | "
            f"Val {mean_val_loss:.4f} | LR {current_lr:.6e}"
        )

        # ---------- best model save ----------
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                },
                os.path.join(checkpoint_dir, "best_model.pth")
            )
            print(f"🌟 Saved best model at epoch {epoch+1}")



        # ---------- save model periodicly ----------
        if (epoch + 1) % save_interval == 0 or (epoch + 1) == epochs:
            save_checkpoint(
                epoch + 1, model, optimizer, mean_train_loss, checkpoint_dir
            )

        # ---------- log update ----------
        train_losses.append(mean_train_loss)
        val_losses.append(mean_val_loss)
        lrs.append(current_lr)
        torch.save(
            {
                "train_losses": train_losses,
                "val_losses": val_losses,
                "lrs": lrs,
                "best_val_loss": best_val_loss,
            },
            log_path,
        )
        
    # ---------- plot loss & lr curve ----------
    os.makedirs(checkpoint_dir, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.title("Training & Validation Loss")
    plt.savefig(os.path.join(checkpoint_dir, "loss_curve.png"))
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(lrs)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.grid(True)
    plt.savefig(os.path.join(checkpoint_dir, "lr_curve.png"))
    plt.close()

    print(f"✅ Training complete. Best val_loss={best_val_loss:.4f}")
    return train_losses, val_losses, lrs


# ------------------------
# main entry
# ------------------------
def main():
    config_path = "./configs/train_config.json"
    with open(config_path, "r") as f:
        config = json.load(f)

    # ====== copy train_config.json to checkpoint_dir ======
    checkpoint_dir = config["train"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    shutil.copy(config_path, os.path.join(checkpoint_dir, "train_config.json"))
    print(f"Copied {config_path} to {checkpoint_dir}")

    model = EnvNet3D(
        hidden_width=config["envnet"]["hidden_width"],
        factorization=config["envnet"]["factorization"],
        factorization_num=config["envnet"]["factorization_num"],
        anchor_num=config["envnet"]["anchor_num"],
        use_pointcloud_pred=config["envnet"]["use_pointcloud_pred"],
        enable_amp_pred=config["envnet"]["enable_amp_pred"],
        enable_phase_head=config["envnet"].get("enable_phase_head", False)
    )
    device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    train_loader, val_loader, _ = create_scatterer_dataloader(
        "/home/newspace/jingpeng/3DCSIYOLO/data",
        batch_size=config["dataloader"]["batch_size"],
        num_workers=config["dataloader"]["num_workers"],
        device=device,
        val_only=config["dataloader"]["val_only"],
        datafilenames=config["dataloader"]["data_filenames"],
        use_log_input=config["dataloader"]["use_log_input"],
    )
    if config["loss"]["loss_type"] == "anchor" and config["envnet"]["anchor_num"] == 1:
        loss_fn = ComputeLoss(
            model=model,
            device=device,
            use_focal=config["loss"]["use_focal"],
            enable_amp_pred=config["envnet"]["enable_amp_pred"],
        )
    else:
        raise ValueError(f"Unknown loss type: {config['loss']['loss_type']}")

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        device=device,
        lr=config["train"]["lr"],
        epochs=config["train"]["epochs"],
        checkpoint_dir=config["train"]["checkpoint_dir"],
        resume=config["train"]["resume"],
        save_interval=config["train"]["save_interval"],
        weight_decay=config["train"]["weight_decay"],
        config=config
    )


if __name__ == "__main__":
    main()
