import torch
import numpy as np
import torch.nn.functional as F



def model_output_postprocess_with_amp(model_output):
    """Post-process model outputs to obtain per-voxel coordinates, confidence, amplitude, and phase.

    Args:
        model_output (list[Tensor]): List of 3 outputs, each (B, 6, D, H, W)

    Returns:
        tuple: (idx_pos_list, confi_list, amp_list, phase_list)
    """
    idx_pos_list = []
    confi_list = []
    amp_list = []
    phase_list = []

    for i in range(len(model_output)):
        pi = model_output[i].sigmoid()  # safe for amp/conf, phase needs mapping

        B, C, D, H, W = pi.shape
        device = pi.device

        # voxel indices
        i_idx = torch.arange(D, device=device).view(1, D, 1, 1)
        j_idx = torch.arange(H, device=device).view(1, 1, H, 1)
        k_idx = torch.arange(W, device=device).view(1, 1, 1, W)

        # offset adjust
        i_mat = (i_idx + pi[:, 0] * 2 - 0.5 + D) % D
        j_mat = (j_idx + pi[:, 1] * 2 - 0.5 + D) % D
        k_mat = torch.clamp(k_idx + pi[:, 2] * 2 - 0.5, 0, D)

        stride = 64 // D
        idx_pos = torch.stack([i_mat, j_mat, k_mat], dim=1) * stride

        # confidence
        confi = pi[:, 3]

        # amplitude = sigmoid * A_max
        amp = pi[:, 4] * 8 - 12

        # phase = sigmoid → [0, 2π]
        #phase = pi[:, 5] * (2 * torch.pi) - torch.pi  # map to [-π, π]
        if len(pi[0])==7:
            phase = torch.atan2(pi[:,5]*2-1,pi[:,6]*2-1)
        elif len(pi[0])==6:
            #phase = pi[:, 5] * (2 * torch.pi) - torch.pi  # map to [-π, π]
            phase = model_output[i][:,5].tanh() * torch.pi
            if D!=64:
                phase = torch.full_like(phase, float("inf"), device=device)
        else:
            phase = torch.full_like(model_output[i][:,4], float("inf"), device=device)

        idx_pos_list.append(idx_pos)
        confi_list.append(confi)
        amp_list.append(amp)
        phase_list.append(phase)

    return idx_pos_list, confi_list, amp_list, phase_list


def postprocess_for_clustering_with_amp(
    idx_pos_list, conf_list, amp_list, phase_list, conf_thres=0.5
):
    """
    Return voxel points as [x, y, z, conf, amp, phase]
    """
    idx_positions = []
    confs = []
    amps = []
    phases = []

    for i in range(len(idx_pos_list)):
        B, _, D, H, W = idx_pos_list[i].shape

        idx_positions.append(idx_pos_list[i].view(B, 3, -1))
        confs.append(conf_list[i].view(B, 1, -1))
        amps.append(amp_list[i].view(B, 1, -1))
        phases.append(phase_list[i].view(B, 1, -1))

    idx_positions = torch.cat(idx_positions, dim=2)  # (B, 3, N)
    confs = torch.cat(confs, dim=2)  # (B, 1, N)
    amps = torch.cat(amps, dim=2)  # (B, 1, N)
    phases = torch.cat(phases, dim=2)  # (B, 1, N)

    outputs = []
    for b in range(idx_positions.shape[0]):
        conf_b = confs[b, 0]  # (N,)
        idx_b = idx_positions[b]  # (3, N)
        amp_b = amps[b, 0]  # (N,)
        pha_b = phases[b, 0]  # (N,)

        mask = conf_b > conf_thres
        if mask.sum() == 0:
            outputs.append(torch.empty(0, 6, device=conf_b.device))
            continue

        xyz = idx_b[:, mask]  # (3, M)
        conf_sel = conf_b[mask].unsqueeze(0)  # (1, M)
        amp_sel = amp_b[mask].unsqueeze(0)  # (1, M)
        pha_sel = pha_b[mask].unsqueeze(0)  # (1, M)

        merged = torch.cat((xyz, conf_sel, amp_sel, pha_sel), dim=0).T
        outputs.append(merged)

    return outputs


def clustering_3d(post_outputs, dis_thres=1.5, max_nms=100):
    """
    Clusters postprocessed 3D detections to filter out nearby or overlapping points.

    Args:
        post_outputs (list[Tensor]): Detection results for each batch (n, 4), where each row is [x, y, z, conf].
        dis_thres (float): 3D distance threshold for clustering.
        max_nms (int): Maximum number of detections to keep after sorting by confidence.

    Returns:
        list[Tensor]: Clustered results for each batch (n, 4), where each row is [x, y, z, conf]. With amp/phase, it's (n, 6).
    """
    preds = []
    for x in post_outputs:
        if x.numel() == 0:
            preds.append(torch.empty(0, 4, device=x.device))
            continue

        # --- sort to obtain voxel with high confidence ---
        x = x[x[:, 3].argsort(descending=True)[:max_nms]]

        # --- calc 3D euclidean dist matrix ---
        xyz = x[:, :3]
        dist = torch.cdist(xyz, xyz, p=2)
        mask = dist > dis_thres

        # --- circular boundary correction (only on fist 2 dim) ---
        circular_mask = torch.ones_like(mask)
        near_boundary = (
            (abs(x[:, 0]) < 1)
            | (abs(64.0 - x[:, 0]) < 1)
            | (abs(x[:, 1]) < 1)
            | (abs(64.0 - x[:, 1]) < 1)
        )
        if near_boundary.any():
            cx, cy = x[:, 0].clone(), x[:, 1].clone()
            cx[abs(x[:, 0]) < 1] += 64.0
            cy[abs(x[:, 1]) < 1] += 64.0
            cx[abs(64.0 - x[:, 0]) < 1] -= 64.0
            cy[abs(64.0 - x[:, 1]) < 1] -= 64.0
            circular_dist = torch.cdist(torch.stack((cx, cy, x[:, 2]), dim=1), xyz, p=2)
            circular_mask = circular_dist > dis_thres
        combined_mask = mask & circular_mask

        # --- merge nearby points ---
        out = torch.zeros_like(x)
        out[0] = x[0]
        for i in range(1, x.shape[0]):
            if torch.all(combined_mask[i, :i]):
                out[i] = x[i]
            else:
                idx = torch.where(combined_mask[i, :i] == False)[0][0]   # merge target
                w_old = out[idx, 3]
                w_new = x[i, 3]
                w_sum = w_old + w_new 

                # ---- weight x,y,z ----
                out[idx, 0:3] = (out[idx, 0:3] * w_old + x[i, 0:3] * w_new) / w_sum

                # ---- additional channel（amp） ----
                if x.shape[1] > 4:
                    a = out[idx, 4:]
                    b = x[i, 4:]
                    a_inf = torch.isinf(a)
                    b_inf = torch.isinf(b)

                    result = out[idx, 4:].clone()
                    both_inf = a_inf & b_inf
                    result[both_inf] = float('inf')

                    a_only_inf = a_inf & (~b_inf)
                    result[a_only_inf] = b[a_only_inf]

                    b_only_inf = (~a_inf) & b_inf
                    result[b_only_inf] = a[b_only_inf]

                    neither_inf = (~a_inf) & (~b_inf)
                    if torch.any(neither_inf):
                        result[neither_inf] = (a[neither_inf] * w_old + b[neither_inf] * w_new) / w_sum

                    out[idx, 4:] = result

                # ---- conf accumulate ----
                out[idx, 3] = w_sum

        # --- post process ---
        out = out[abs(out[:, 1]) > 1e-6]  # remove zero rows
        out[:, 2] += 1.0  # delay correction
        out = out[out[:, 0] > 0]
        out[:, 3] /= out[:, 3].sum() + 1e-12  # conf normalization
        out_th = out[:, 3].mean() / 3.0
        preds.append(out[out[:, 3] > out_th])

    return preds


def light_spot_index2theta_phi_tau(index, num_row, num_col, delta_f, num_subcarrier):
    """Convert a 3D light spot index into angular and delay domain parameters.

    This function maps a discrete 3D index (row, column, delay) from a light spot
    or antenna array representation into its corresponding physical parameters:
    elevation angle (theta), azimuth angle (phi), and path delay (tau).

    Args:
        index (tuple or list of int): A 3-element index (row_index, col_index, tau_index)
            representing the position in the angular-delay grid.
        num_row (int): The number of rows in the grid (corresponding to the azimuth dimension).
        num_col (int): The number of columns in the grid (corresponding to the elevation dimension).
        delta_f (float): The subcarrier spacing in Hz.
        num_subcarrier (int): The total number of subcarriers used in the frequency domain.

    Returns:
        tuple:
            - theta (float): Polar angle in radians, derived from the column index.
            - phi (float): Azimuth angle in radians, derived from the row index.
            - tau (float): Propagation delay in seconds, derived from the delay index.
    """
    row_index = index[0]
    col_index = index[1]
    tau_index = index[2]
    if col_index < num_col / 2:
        cos_theta = col_index / (num_col / 2)
        theta = np.arccos(cos_theta)
    else:
        cos_theta = (col_index - num_col) / (num_col / 2)
        theta = np.arccos(cos_theta)

    if row_index < num_row / 2:
        sin_phi = row_index / (num_row / 2) / np.sin(theta)
        phi = np.arcsin(sin_phi)
    else:
        sin_phi = (row_index - num_row) / (num_row / 2) / np.sin(theta)
        phi = np.arcsin(sin_phi)
    tau = tau_index / (delta_f * num_subcarrier)
    return theta, phi, tau


def theta_phi_tau2scatterer_pos(Tx_pos, Rx_pos, theta, phi, tau):
    """Compute the 3D position of a scatterer based on geometric parameters derived
    from CSI, assuming the scatterer lies on an ellipsoid formed by constant path delay.

    Args:
        Tx_pos (np.ndarray): The 3D position of the transmitter, shape (3,).
        Rx_pos (np.ndarray): The 3D position of the receiver, shape (3,).
        theta (float): Polar angle (measured from +z axis) in spherical coordinates, in radians.
        phi (float): Azimuth angle (measured counterclockwise from +x axis in the xy-plane), in radians.
        tau (float): Path delay in seconds, representing the total propagation time from Tx to Rx via the scatterer.

    Returns:
        np.ndarray: The estimated 3D position of the scatterer, shape (3,).

    Notes:
        - The locus of all possible scatterer positions corresponding to a given delay τ
          is an ellipsoid with the Tx and Rx as its two foci.
        - The semi-major axis `a` of the ellipsoid is determined from the total path length
          `a = (c * τ + 2 * c0) / 2`, where `c0` is half the Tx–Rx distance.
        - The eccentricity `e = c0 / a` characterizes how elongated the ellipsoid is.
        - The intersection point between the ellipsoid and the ray defined by (θ, φ)
          from the transmitter gives the scatterer position.

    """
    Tx_pos = np.squeeze(Tx_pos)
    Rx_pos = np.squeeze(Rx_pos)
    lightspeed = 3e8
    c = np.linalg.norm(Tx_pos - Rx_pos) / 2
    a = (tau * lightspeed + 2 * c) / 2
    scatter_direction_vecter = np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
    Rx_Tx_direction_vecter = (Rx_pos - Tx_pos) / 2 / c
    cos_alpha = np.dot(scatter_direction_vecter, Rx_Tx_direction_vecter)
    e = c / a
    length = (a * (1 - e * e)) / (1 - e * cos_alpha)
    return Tx_pos + length * scatter_direction_vecter


def locate_scatterers_in_real_world(
    light_spot_indices,
    Tx_positions,
    Rx_positions,
    Tx_orientations,
    num_row,
    num_col,
    delta_f,
    num_subcarrier,
):
    """Estimate the 3D positions of scatterers from CSI light spot indices.

    Args:
        light_spot_indices (list[np.ndarray]): A list of light spot index arrays for each Tx–Rx pair.
            Each array has shape (num_scatterers, 3), where each row represents
            [row_index, col_index, delay_index].
        Tx_positions (np.ndarray): The 3D positions of transmitters, shape (num_pairs, 3).
        Rx_positions (np.ndarray): The 3D positions of receivers, shape (num_pairs, 3).
        Tx_orientations (np.ndarray): The orientations of transmitters in Sionna form, shape (num_pairs, 3).
        num_row (int): Number of vertical grid points in the light spot map.
        num_col (int): Number of horizontal grid points in the light spot map.
        delta_f (float): Subcarrier spacing in Hz.
        num_subcarrier (int): Total number of subcarriers.

    Returns:
        list[np.ndarray]: A list containing the estimated scatterer positions for each Tx–Rx pair.
            Each element has shape (num_scatterers, 3), representing 3D scatterer coordinates.

    Notes:
        - This function converts light spot indices (representations of θ, φ, τ in CSI space)
          into actual scatterer coordinates in 3D space.
        - The conversion process includes two main steps:
            1. Mapping the grid indices to physical parameters (θ, φ, τ).
            2. Converting (θ, φ, τ) to Cartesian scatterer coordinates using geometric constraints.
        - The resulting positions correspond to points on ellipsoids defined by the given Tx–Rx pair.
    """
    scatterer_positions = []
    for id in range(len(light_spot_indices)):

        light_spot_index = light_spot_indices[id]
        tx_pos = Tx_positions[id]
        rx_pos = Rx_positions[id]
        num_scatterers = light_spot_index.shape[0]
        scatterer_positions.append(np.zeros((num_scatterers, 3)))
        # Compute the distances and angles for each scatterer
        for i in range(num_scatterers):
            index = light_spot_index[i]
            theta, phi, tau = light_spot_index2theta_phi_tau(
                index, num_row, num_col, delta_f, num_subcarrier
            )
            scatterer_pos = theta_phi_tau2scatterer_pos(tx_pos, rx_pos, theta, phi, tau)
            scatterer_positions[id][i] = scatterer_pos
    return scatterer_positions


def restore_scatterers_from_targets(target, num_row, num_col, left_num_delay, scaling_ratio):
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    target = np.array(target, dtype=float)

    if target.size == 0:
        return np.zeros((0, 3), dtype=int), np.zeros((0,), dtype=np.complex128), {'amp_log': np.array([]), 'phase': np.array([])}

    if target.ndim == 3 and target.shape[0] == 2:
        anchor_indices = target[0]   # (M,5)
        offsets = target[1]         # (M,5)
    elif target.ndim == 2 and target.shape[1] == 5:
        raise ValueError("target appears to be a single (M,5) array — expected outer array [anchor_indices, offset_list].")
    else:
        try:
            anchor_indices = np.array(target[0], dtype=float)
            offsets = np.array(target[1], dtype=float)
        except Exception as e:
            raise ValueError("Unrecognized target format. Expect np.array([anchor_indices, offset_list]) or torch tensor.") from e

    if anchor_indices.shape[0] != offsets.shape[0]:
        m = min(anchor_indices.shape[0], offsets.shape[0])
        anchor_indices = anchor_indices[:m]
        offsets = offsets[:m]

    off_xyz = offsets[:, 0:3]        # (M,3)
    amp_log = offsets[:, 3]          # (M,)
    phase = offsets[:, 4]            # (M,)

    anchor_r = anchor_indices[:, 0]
    anchor_c = anchor_indices[:, 1]
    anchor_d = anchor_indices[:, 2]

    # scatter coord in output-scaled grid:
    x_out = anchor_r + off_xyz[:, 0]
    y_out = anchor_c + off_xyz[:, 1]
    z_out = anchor_d + off_xyz[:, 2]

    x_orig = x_out / scaling_ratio
    y_orig = y_out / scaling_ratio
    z_orig = z_out / scaling_ratio  # (orig_delay - 1)

    # recover delay index
    delay_orig = z_orig + 1.0
    # --- circular boundary（wrap around） ---
    x_orig = np.mod(x_orig, num_row)
    y_orig = np.mod(y_orig, num_col)

    pts = np.stack([x_orig, y_orig, delay_orig], axis=1)

    mag = np.exp(amp_log)
    complex_amps = mag * np.exp(1j * phase)

    keep_pts = []
    keep_amps = []
    keep_amp_log = []
    keep_phase = []

    for i in range(len(pts)):
        p = pts[i]
        if len(keep_pts) == 0:
            keep_pts.append(p)
            keep_amps.append(complex_amps[i])
            keep_amp_log.append(amp_log[i])
            keep_phase.append(phase[i])
            continue

        d = np.linalg.norm(np.array(keep_pts) - p, axis=1)

        if np.any(d < 0.01):
            continue

        keep_pts.append(p)
        keep_amps.append(complex_amps[i])
        keep_amp_log.append(amp_log[i])
        keep_phase.append(phase[i])

    return (
        np.array(keep_pts),
        np.array(keep_amps),
        {
            "amp_log": np.array(keep_amp_log),
            "phase": np.array(keep_phase)
        }
    )

def AngleDelay2AntennaFreq2(CSI):
    N = len(CSI)
    reconstruct_CSI = np.zeros((N, 64, 64, 1024), dtype=np.complex64)

    for i, CSI_sample in enumerate(CSI):
        # CSI_sample: (2, 64, 64, D)
        real = CSI_sample[0]
        imag = CSI_sample[1]
        complex_CSI = real + 1j * imag   # -> (64, 64, D)
        D = complex_CSI.shape[-1]

        # ---- Step 1: zero pad to 1024 ----
        CSI_pad = np.zeros((64, 64, 1024), dtype=np.complex64)
        if hasattr(complex_CSI,"cpu"):
            CSI_pad[..., 1:D+1] = np.array(complex_CSI.cpu())
        else:
            CSI_pad[..., 1:D+1] = np.array(complex_CSI)

        # ---- Step 2: FFT along last axis ----
        CSI_fft = np.fft.fft(CSI_pad, axis=-1)   # (64,64,1024)

        # ---- Step 3: IFFT2 along first two axes ----
        CSI_ifft2 = np.fft.ifft2(CSI_fft, axes=(0, 1))  # (64,64,1024)

        reconstruct_CSI[i] = CSI_ifft2

    return reconstruct_CSI

