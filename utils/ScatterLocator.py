import torch
import numpy as np
def light_spot_index2theta_phi_tau_torch(index, num_row, num_col, delta_f, num_subcarrier):
    """
    PyTorch version of light_spot_index2theta_phi_tau using original if/else logic.
    Supports tensor input on CPU or GPU.
    """
    def to_real_scalar(x):
        if torch.is_tensor(x):
            if x.is_complex():
                x = x.real
            return x.item()

        # numpy complex
        if isinstance(x, np.ndarray):
            x = np.asarray(x)
            if np.iscomplexobj(x):
                x = x.real
            return float(x)

        # python complex
        if isinstance(x, complex):
            return float(x.real)

        # numpy scalar
        if isinstance(x, (np.float32, np.float64, np.int64, np.int32)):
            return float(x)

        # python scalar (int / float)
        return float(x)
    row_index = to_real_scalar(index[0])
    col_index = to_real_scalar(index[1])
    tau_index = to_real_scalar(index[2])
    amp = to_real_scalar(index[4]) if index.shape[0] > 4 else 0.0

    # Compute theta
    if col_index < num_col / 2:
        cos_theta = col_index / (num_col / 2)
    else:
        cos_theta = (col_index - num_col) / (num_col / 2)
    theta = torch.acos(torch.tensor(cos_theta, dtype=torch.float32))

    # Compute phi
    if row_index < num_row / 2:
        sin_phi = row_index / (num_row / 2) / torch.sin(theta)
    else:
        sin_phi = (row_index - num_row) / (num_row / 2) / torch.sin(theta)
    phi = torch.asin(torch.tensor(sin_phi, dtype=torch.float32))

    # Compute tau
    tau = torch.tensor(tau_index / (delta_f * num_subcarrier), dtype=torch.float32)

    return theta, phi, tau, amp


def theta_phi_tau2scatterer_pos_torch(Tx_pos, Rx_pos, theta, phi, tau):
    """
    Torch version of theta_phi_tau2scatterer_pos
    """
    Tx_pos = Tx_pos.to(theta.device).squeeze()
    Rx_pos = Rx_pos.to(theta.device).squeeze()
    lightspeed = 3e8
    c = torch.norm(Tx_pos - Rx_pos) / 2
    a = (tau * lightspeed + 2 * c) / 2
    scatter_direction_vecter = torch.tensor([
        torch.sin(theta) * torch.cos(phi),
        torch.sin(theta) * torch.sin(phi),
        torch.cos(theta)
    ], device=theta.device)
    Rx_Tx_direction_vecter = (Rx_pos - Tx_pos) / (2 * c)
    cos_alpha = torch.dot(scatter_direction_vecter, Rx_Tx_direction_vecter)
    e = c / a
    length = (a * (1 - e * e)) / (1 - e * cos_alpha)
    return Tx_pos + length * scatter_direction_vecter


def locate_scatterers_in_real_world(light_spot_indices, Tx_positions, Rx_positions,
                                          Tx_orientations, num_row, num_col,
                                          delta_f, num_subcarrier, device='cuda'):
    """
    Torch version of locate_scatterers_in_real_world using original index-to-angle logic.
    """
    Tx_positions = Tx_positions.to(device)
    Rx_positions = Rx_positions.to(device)

    scatterer_positions = []

    for id in range(len(light_spot_indices)):
        light_spot_index = light_spot_indices[id]
        if torch.is_tensor(light_spot_index):
            light_spot_index = light_spot_index.to(device)
        tx_pos = Tx_positions[id]
        rx_pos = Rx_positions[id]
        num_scatterers = light_spot_index.shape[0]

        scatterer_positions.append(torch.zeros((num_scatterers, 4), device=device))

        for i in range(num_scatterers):
            index = light_spot_index[i]
            theta, phi, tau, amp = light_spot_index2theta_phi_tau_torch(
                index, num_row, num_col, delta_f, num_subcarrier)
            scatterer_pos = theta_phi_tau2scatterer_pos_torch(tx_pos, rx_pos, theta, phi, tau)
            scatterer_positions[id][i] = torch.cat((scatterer_pos, torch.tensor(amp, device=scatterer_pos.device).unsqueeze(0)), dim=0)

    return scatterer_positions
