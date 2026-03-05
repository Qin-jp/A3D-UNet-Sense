import torch
import math

NCUT = 64
NT = 64
NC = 1024
DF = 100e3
c = 3e8


def fscore(dist1, dist2, threshold=0.001):
    precision_1 = torch.mean((dist1 < threshold).float())
    precision_2 = torch.mean((dist2 < threshold).float())
    fscore = 2 * precision_1 * precision_2 / (precision_1 + precision_2 + 1e-12)
    return fscore, precision_1, precision_2


def pair_distance(A, B):
    A = A.to(B.device)
    dist_mat = torch.cdist(A, B, p=2) ** 2
    dist_A_to_B = torch.min(dist_mat, dim=1)[0]
    dist_B_to_A = torch.min(dist_mat, dim=0)[0]
    return dist_A_to_B, dist_B_to_A


def cal_metric_pos_amp(label_pos, pred_pos, detect_thres=1.0):
    label_xyz = label_pos[:, :3]
    pred_xyz = pred_pos[:, :3]

    dist1, dist2 = pair_distance(label_xyz, pred_xyz)
    f_score, pd, recall = fscore(dist1, dist2, threshold=detect_thres)

    matched_dist = dist1[dist1 < detect_thres]
    if matched_dist.numel() > 0:
        rmse_pos = torch.sqrt(torch.mean(matched_dist))
    else:
        rmse_pos = torch.tensor(math.sqrt(detect_thres) * 2, device=pred_xyz.device)

    dist_mat = torch.cdist(label_xyz, pred_xyz, p=2)
    min_dist, min_idx = dist_mat.min(dim=1)  # (N,)

    matched_mask = min_dist < detect_thres

    if matched_mask.any():
        label_intensity = label_pos[matched_mask, 3]
        pred_intensity = pred_pos[min_idx[matched_mask], 3]

        rmse_intensity = torch.sqrt(torch.mean((label_intensity - pred_intensity - label_intensity.mean() + pred_intensity.mean()) ** 2))
    else:
        rmse_intensity = torch.tensor(detect_thres * 2, device=pred_xyz.device)

    return {
        "F-score": f_score.item(),
        "PD (Precision)": pd.item(),
        "Recall": recall.item(),
        "RMSE": rmse_pos.item(),  
        "Intensity RMSE": rmse_intensity.item(),  
    }

