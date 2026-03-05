import numpy as np
from scipy.linalg import eigh
from numpy.fft import ifft
import torch
import numpy as np

def theta_phi_tau2light_spot_index_music(theta,phi,tau,num_row,num_col,delta_f,num_subcarrier):
    index=torch.zeros((3,))
    if torch.cos(theta)<0:
        index[1]=(1+torch.cos(theta)/2)*num_col
    else:
        index[1]=torch.cos(theta)/2*num_col
    if torch.sin(phi)<0:
        index[2]=(1+torch.sin(theta)*torch.sin(phi)/2)*num_row
    else:
        index[2]=torch.sin(theta)*torch.sin(phi)/2*num_row
    index[0]=delta_f*tau*num_subcarrier
    return index

def real_img2complex(real_img):
    """
    Convert a 2-channel real image to a complex-valued array.
    
    Args:
        real_img: np.ndarray, shape (..., 2), where the last dimension represents [real, imag]
    
    Returns:
        complex_array: np.ndarray, shape (...), complex-valued
    """
    real_part = real_img[:, 0]
    imag_part = real_img[:, 1]
    complex_array = real_part + 1j * imag_part
    return complex_array

def AngleDelay2AntennaFreq(CSI_angle_delay, num_rows=64, num_cols=64):
    """
    Inverse of AntennaFreq2AngleDelay.
    Convert CSI from angle-delay domain back to antenna-frequency domain.

    Args:
        CSI_angle_delay: np.ndarray, shape (n, num_subcarriers, num_rows, num_cols), complex64
        num_rows: number of antenna rows
        num_cols: number of antenna columns

    Returns:
        CSI_antenna_freq: np.ndarray, shape (n, num_subcarriers, num_rows*num_cols), complex64
                          (same layout as original CSI before transform)
    """
    n, num_subcarriers, _, _ = CSI_angle_delay.shape
    CSI_antenna_freq = np.zeros((n, num_subcarriers, num_rows, num_cols), dtype=np.complex64)

    for i in range(n):
        # Step 1: FFT over delay axis (delay → frequency)
        H_angle_freq = np.fft.fft(CSI_angle_delay[i], axis=0)

        # Step 2: IFFT2 over angle axes (angle → spatial/antenna)
        H_space_freq = np.fft.ifft2(H_angle_freq, axes=(1, 2))

        CSI_antenna_freq[i] = H_space_freq

    return CSI_antenna_freq


# H has shape (Nrows, Ncols, Nsub)
def flatten_H(H):
    Nrows, Ncols, Nsub = H.shape
    H_flat = H.reshape(Nrows*Ncols, Nsub)  
    return H_flat

def steering_URA(theta_deg, phi_deg, Nrows, Ncols, d=0.5, wavelength=1.0):
    # theta: elevation from boresight; phi: azimuth
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)
    k = 2*np.pi/wavelength
    a_row = np.exp(1j * k * d * np.arange(Nrows) * np.cos(theta))           # row dir
    a_col = np.exp(1j * k * d * np.arange(Ncols) * np.sin(theta) * np.sin(phi)) # col dir
    a = np.outer(a_row, a_col).reshape(-1)
    return a / np.linalg.norm(a)

# MUSIC using X_virtual (Nant x Nsub)
def music_spatial_gram(X_virtual, num_sources, Nrows, Ncols, grid_theta, grid_phi, eps=1e-12):
    """
    Efficient MUSIC using Gram matrix trick.
    X_virtual: Nant x Nsub (4096 x 64)
    num_sources: expected number of sources (L)
    Returns spatial spectrum P (len(grid_theta), len(grid_phi))
    """
    Nant, Nsub = X_virtual.shape
    # 1) Gram matrix (small: Nsub x Nsub)
    G = (X_virtual.conj().T @ X_virtual) / Nsub   # shape (Nsub, Nsub)
    # 2) eigendecompose G
    eigvals, eigvecs = eigh(G)  # ascending
    # pick top-r largest eigenpairs
    idx_top = np.argsort(eigvals)[-num_sources:]
    lam_top = eigvals[idx_top]               # length r
    V_top  = eigvecs[:, idx_top]             # shape (Nsub, r)
    # avoid tiny/zero eigenvalues
    lam_top = np.maximum(lam_top, eps)
    Sigma_inv = np.diag(1.0 / np.sqrt(lam_top))  # r x r
    # 3) build signal subspace U_s = X * V_top * Sigma^{-1}
    U_s = X_virtual @ V_top @ Sigma_inv        # shape (Nant, r)
    # optionally normalize columns of U_s
    U_s = U_s / np.linalg.norm(U_s, axis=0, keepdims=True)

    # Precompute a^H a term may be 1 if steering is normalized
    P = np.zeros((len(grid_theta), len(grid_phi)), dtype=float)
    from joblib import Parallel, delayed

    def compute_music_phi_row(th, grid_phi, Nrows, Ncols, U_s):
        row_P = np.zeros(len(grid_phi))
        for pi, ph in enumerate(grid_phi):
            a = steering_URA(th, ph, Nrows, Ncols).reshape(-1, 1)  # (Nant,1)
            aHa = float((a.conj().T @ a).squeeze().real)
            proj = U_s.conj().T @ a
            proj_norm2 = float((proj.conj().T @ proj).squeeze().real)
            denom = aHa - proj_norm2
            if denom <= 0:
                row_P[pi] = 1e12
            else:
                row_P[pi] = 1.0 / denom
        return row_P

    results = Parallel(n_jobs=-1, backend='loky')(
        delayed(compute_music_phi_row)(th, grid_phi, Nrows, Ncols, U_s)
        for th in grid_theta
    )

    P = np.array(results)
    return P

def estimate_delay_by_projection(H, a_space, freqs, zpad=8):
    # H: Nant x Nsub (flattened H)
    # a_space: Nant (space steering for one direction)
    Nant, Nsub = H.shape
    y = a_space.conj().T @ H   # length Nsub, shape (Nsub,)
    # option 1: IFFT-based
    Y = ifft(y, n=Nsub*zpad)   # zero-padding improves time resolution
    # time axis (samples) -> convert to delay: tau = sample_index / (Nsub*Delta_f)
    # But we need Delta_f and sampling; we will assume freq spacing equal
    # find peak:
    idx = np.argmax(np.abs(Y))
    # delay estimate in seconds (if freqs are equally spaced with spacing df)
    df = freqs[1] - freqs[0]
    tau_est = idx / (Nsub * zpad * df)
    return tau_est, y, Y


def find_multiple_peaks_2d(P, grid_theta, grid_phi, num_sources=2, min_distance=1):
    flat_P = P.flatten()
    idx_sorted = np.argsort(flat_P)[::-1]
    peaks = []
    visited = np.zeros_like(P, dtype=bool)
    for idx in idx_sorted:
        ti, pi = np.unravel_index(idx, P.shape)
        if visited[max(0, ti-min_distance):ti+min_distance+1,
                   max(0, pi-min_distance):pi+min_distance+1].any():
            continue
        peaks.append((grid_theta[ti], grid_phi[pi]))
        visited[max(0, ti-min_distance):ti+min_distance+1,
                max(0, pi-min_distance):pi+min_distance+1] = True
        if len(peaks) >= num_sources:
            break
    return peaks

# ====================================================
# MUSIC
# ====================================================

def music_estimator(CSI, num_sources=2,
                    grid_theta=np.linspace(0, 90, 91),
                    grid_phi=np.linspace(0, 90, 91),
                    d=0.5, wavelength=1.0,
                    df=0.1, freq0=0.0,
                    zpad=8, min_distance=1):
    """
    Args:
        CSI: ndarray, shape (Nrows, Ncols, Nsub)
        num_sources: number of paths to estimate
        grid_theta, grid_phi: search grids for angles
        d, wavelength: array parameters
        df, freq0: frequency spacing and starting frequency
        zpad: IFFT zero-padding factor
        min_distance: minimum distance between peaks

    Returns:
        peaks: list of (theta, phi, tau, amplitude)
    """
    Nrows, Ncols, Nsub = CSI.shape
    Nant = Nrows * Ncols
    freqs = freq0 + np.arange(Nsub) * df

    X_virtual = flatten_H(CSI)

    P = music_spatial_gram(X_virtual, num_sources, Nrows, Ncols, grid_theta, grid_phi)

    peaks_angle = find_multiple_peaks_2d(P, grid_theta, grid_phi,
                                         num_sources=num_sources,
                                         min_distance=min_distance)

    results = []
    for theta, phi in peaks_angle:
        a_space = steering_URA(theta, phi, Nrows, Ncols, d=d, wavelength=wavelength)
        tau_est, y, Y = estimate_delay_by_projection(X_virtual, a_space, freqs, zpad=zpad)
        amp_est = np.abs(np.max(y))
        results.append((theta, phi, tau_est, amp_est))

    return results, P