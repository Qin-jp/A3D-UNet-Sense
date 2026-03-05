import sys
from pathlib import Path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))
import torch
import numpy as np
from tqdm import tqdm
from utils.ScatterLocator import locate_scatterers_in_real_world
from utils.metric import cal_metric_pos_amp
from utils.postprocess import AngleDelay2AntennaFreq2,restore_scatterers_from_targets
from MUSIC_utilis import music_estimator, AngleDelay2AntennaFreq, real_img2complex, theta_phi_tau2light_spot_index_music
from dataset.dataset import create_scatterer_dataloader
import warnings
import time
warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)

def add_noise_to_complex_csi(CSI, SNR_dB):
    signal_power = (np.abs(CSI)**2).sum()
    N = CSI.size 
    noise_std = np.sqrt(signal_power / (2 * N * 10**(SNR_dB/10)))
    noise = (np.random.randn(*CSI.shape) + 1j * np.random.randn(*CSI.shape)) * noise_std
    noisy_CSI = CSI + noise
    nmse = 10 * np.log10((np.abs(noise)**2).sum() / signal_power + 1e-12)
    return noisy_CSI, nmse

# ==========================
# Validation Loop for MUSIC
# ==========================
def validate_music(dataloader, device, 
                   num_sources=2,
                   num_row=8, num_col=8,
                   delta_f=100e6/1024, num_subcarrier=1024,
                   detect_thres=2.0**2,
                   visualize=False,
                   SNR_dB=float("inf")):
    """
    Run MUSIC detection on the dataset and evaluate results.
    Args:
        dataloader: DataLoader, batch contains keys "CSI", "GT", "scatter_pos", "Tx_pos", "Rx_pos", etc.
        device: torch.device
        num_sources: Number of paths estimated by MUSIC
        num_row, num_col: Array size
        delta_f, num_subcarrier: Subcarrier parameters
        detect_thres: Evaluation distance threshold
        visualize: Whether to visualize the spectrum (optional)
    Returns:
        avg_metrics: dict containing average F-score, Precision, RMSE.
    """
    all_fscore, all_precision, all_rmse, all_amp_rmse = [], [], [], []
    print(f"🎯 Start MUSIC-based validation, using {num_sources} paths ...")
    device = "cpu"
    capacity_index = []
    for batch in tqdm(dataloader, desc="MUSIC Validation", ncols=100):
        CSI_batch = batch["CSI"].numpy()  # shape: (B, 2, Nrows, Ncols, Nsub)
        CSI_batch_for_capacity = AngleDelay2AntennaFreq2(CSI_batch)
        CSI_batch = real_img2complex(CSI_batch)  

        targets = batch["GT"]        
        scatter_idx_reconstruct=[]
        amps_log_list_orig=[]
        CSI_batch_AF = AngleDelay2AntennaFreq(CSI_batch,num_rows=64,num_cols=64)  
        CSI_batch_AF = np.transpose(CSI_batch_AF, (0,2,3,1))  
        scatter_pos_idx = batch["SPI"]
        Tx_pos = batch["Tx_pos"]
        Rx_pos = batch["Rx_pos"]
        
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

        scatter_pos_idx = scatter_idx_reconstruct

        batch_size = CSI_batch_AF.shape[0]
        for b in range(batch_size):
            CSI = CSI_batch_AF[b]
            
            # ----------------------
            # Step 1. MUSIC
            # ----------------------
            noisy_CSI,_ = add_noise_to_complex_csi(CSI,SNR_dB)
            results, P = music_estimator(
                noisy_CSI,
                num_sources=num_sources,
                grid_theta=np.linspace(0, 180, 181),
                grid_phi=np.linspace(-90, 90, 181),
                df=delta_f * 1024 / 64,
                zpad=8,
                freq0=28e9,
                min_distance=1
            )
            # ----------------------
            # Step 2. transform MUSIC results to scatterer positions
            # ----------------------
            pred_idx = []
            for theta, phi, tau, amp in results:
                pred_idx.append([theta* torch.pi / 180, phi* torch.pi / 180, tau, 0, torch.log((torch.tensor(amp) + 1e-12)/16), 0])
            pred_idx = torch.tensor(pred_idx,dtype=torch.float32).to(device)
            pred_light_spot_idx=[theta_phi_tau2light_spot_index_music(
                pred_idx[ii, 0],
                pred_idx[ii, 1],
                pred_idx[ii, 2],
                num_row,
                num_col,
                delta_f,
                num_subcarrier
            ) for ii in range(pred_idx.shape[0])]
            pred_light_spot_idx=torch.stack(pred_light_spot_idx, dim=0)  # shape: (num_peaks, 3)
            extra = pred_idx[:, 3:]   # (num_peaks, 3)
            pred_light_spot_idx = torch.cat([pred_light_spot_idx.to(device), extra], dim=1)
            pred_light_spot_idx[:, 2] += 1
            gt_scatter_pos = locate_scatterers_in_real_world(
                scatter_pos_idx[b].unsqueeze(0),
                Tx_pos[b].unsqueeze(0),
                Rx_pos[b].unsqueeze(0),
                Tx_orientations=None,
                num_row=num_row,
                num_col=num_col,
                delta_f=delta_f,
                num_subcarrier=num_subcarrier,
            )
            pred_scatter_pos = locate_scatterers_in_real_world(
                pred_light_spot_idx.unsqueeze(0),
                Tx_pos[b].unsqueeze(0),
                Rx_pos[b].unsqueeze(0),
                Tx_orientations=None,
                num_row=num_row,
                num_col=num_col,
                delta_f=delta_f,
                num_subcarrier=num_subcarrier,
            )

            # ----------------------
            # Step 3. filter
            # ----------------------
            gt_valid = gt_scatter_pos[0][~torch.isnan(gt_scatter_pos[0]).any(dim=1)]
            pred_valid = pred_scatter_pos[0][~torch.isnan(pred_scatter_pos[0]).any(dim=1)]

            if gt_valid.numel() == 0 or pred_valid.numel() == 0:
                continue

            # ----------------------
            # Step 4. calc index
            # ----------------------
            metrics = cal_metric_pos_amp(gt_valid, pred_valid, detect_thres=detect_thres)
            all_fscore.append(metrics["F-score"])
            all_precision.append(metrics["PD (Precision)"])
            all_rmse.append(metrics["RMSE"])
            all_amp_rmse.append(metrics["Intensity RMSE"])
            # ----------------------
            # Step 5. visualize
            # ----------------------
            if visualize:
                import matplotlib.pyplot as plt
                plt.imshow(P, extent=[0, 90, 0, 90], origin="lower")
                plt.title(f"Batch {b} MUSIC Spectrum")
                plt.xlabel("Phi (°)")
                plt.ylabel("Theta (°)")
                plt.show()

    # ----------------------
    # Step 6. sum up results
    # ----------------------
    avg_metrics = {
        "F-score": np.mean(all_fscore) if all_fscore else 0.0,
        "PD (Precision)": np.mean(all_precision) if all_precision else 0.0,
        "RMSE": np.mean(all_rmse) if all_rmse else 0.0,
        "Intensity RMSE": np.mean(all_amp_rmse) if all_amp_rmse else 0.0,
    }
    print("\n✅ MUSIC Validation finished.")
    print(f"Avg Metric = {avg_metrics}")
    return avg_metrics


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SNR_dB_list = [-15,-10, -5,0, 5,10, 15,]
    print(f"Running on {device}")

    use_train_loader=False
    if use_train_loader:
        [val_loader,_,_] = create_scatterer_dataloader(
        "/home/newspace/jingpeng/3DCSIYOLO/data",
        batch_size=32,
        num_workers=4,
        device=device,
        val_only=False
    )
    else:
        [val_loader] = create_scatterer_dataloader(
        "/home/newspace/jingpeng/3DCSIYOLO/data",
        batch_size=8,
        num_workers=4,
        device=device,
        val_only=True
    )

    for SNR in SNR_dB_list:
        metric=validate_music(val_loader,device, num_sources=10,
                   num_row=64, num_col=64,
                   delta_f=100e6/1024, num_subcarrier=1024,
                   detect_thres=2.0**2, visualize=False,
                   SNR_dB=SNR)
    print("----- Final MUSIC Validation Metrics -----")
    print(f"F-score: {metric['F-score']:.4f}")
    print(f"Precision: {metric['PD (Precision)']:.4f}")
    print(f"RMSE: {metric['RMSE']:.4f} m")
    print("---------------------")



if __name__ == "__main__":
    import sys
    #log_file = open("baseline/MUSIC/log_file_SNR.txt", "a", encoding="utf-8")

    # redirect stdout to log file
    #sys.stdout = log_file    
    main()