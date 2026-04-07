import numpy as np
import os

def theta_phi_tau2light_spot_index(theta,phi,tau,num_row,num_col,delta_f,num_subcarrier):
    """Map the incident path parameters (theta, phi, tau) to their corresponding indices 
    in the CSI light spot representation.

    Args:
        theta (float): The polar angle in the spherical coordinate system, measured from 
            the +z axis downward, in the range [0, π].  
            (Note: If using elevation angle, convert via θ = π/2 - elevation.)
        phi (float): The azimuth angle in the xy-plane, measured counterclockwise 
            from the +x axis toward the +y axis, in the range [-π, π].
        tau (float): Path propagation delay in seconds, determining the frequency-domain shift in CSI.
        num_row (int): Number of rows in the CSI (vertical spatial dimension of the array).
        num_col (int): Number of columns in the CSI (horizontal spatial dimension of the array).
        delta_f (float): Subcarrier spacing in Hz.
        num_subcarrier (int): Number of subcarriers used for normalization in the delay dimension.

    Returns:
        np.ndarray: A 3-element array representing the [row_index, col_index, depth_index], where:
            - index[0]: Vertical index, derived from sin(theta) * sin(phi)
            - index[1]: Horizontal index, derived from cos(theta)
            - index[2]: Frequency/delay index, derived from tau

    Notes:
        - The horizontal (column) mapping uses cos(theta) to distinguish directions above or below the z-axis.
        - The vertical (row) mapping uses sin(theta)*sin(phi) to represent elevation and azimuth jointly.
        - The delay index is computed as delta_f * tau * num_subcarrier, corresponding to its 
          relative location in the frequency-domain CSI representation.
    """
    index=np.zeros((3,))
    if np.cos(theta)<0:
        index[1]=(1+np.cos(theta)/2)*num_col
    else:
        index[1]=np.cos(theta)/2*num_col
    if np.sin(phi)<0:
        index[0]=(1+np.sin(theta)*np.sin(phi)/2)*num_row
    else:
        index[0]=np.sin(theta)*np.sin(phi)/2*num_row
    index[2]=delta_f*tau*num_subcarrier
    return index

def compute_AoD(tx_pos, scatter_pos, tx_angle):
    """Compute the Angle of Departure (AoD) from the transmitter to the scatterer.
    Args:
        tx_pos (np.ndarray): The position of the transmitter (3,).
        scatter_pos (np.ndarray): The position of the scatterer (3,).
        tx_angle (np.ndarray): The orientation of the transmitter in Sionna form (3,).
    Returns:
        tuple: A tuple containing the elevation angle (theta) and azimuth angle (phi) in radians.
    """
    tx_theta=tx_angle[1]
    tx_phi=tx_angle[0]
    v=scatter_pos-tx_pos
    v_theta=np.arccos(v[2]/np.linalg.norm(v))
    v_phi=np.arctan2(v[1],v[0])
    theta=v_theta-tx_theta
    phi=v_phi-tx_phi    
    return theta, phi

def locate_scatterers_in_CSI(scatterer_positions, Tx_positions, Rx_positions, Tx_orientations, num_row,num_col,delta_f,num_subcarrier):
    """Locate the corresponding CSI light spot indices of given 3D scatterers.

    Args:
        scatterer_positions (list[np.ndarray]): A list of scatterer position arrays for each Tx–Rx pair.
            Each array has shape (num_scatterers, 3), where each row represents the 3D coordinates of one scatterer.
        Tx_positions (np.ndarray): The 3D positions of transmitters, shape (num_pairs, 3).
        Rx_positions (np.ndarray): The 3D positions of receivers, shape (num_pairs, 3).
        Tx_orientations (np.ndarray): The orientations of transmitters in Sionna format, shape (num_pairs, 3).
        num_row (int): Number of vertical grid points in the light spot map.
        num_col (int): Number of horizontal grid points in the light spot map.
        delta_f (float): Subcarrier spacing in Hz.
        num_subcarrier (int): Total number of subcarriers.

    Returns:
        list[np.ndarray]: A list of index arrays for each Tx–Rx pair.
            Each array has shape (num_scatterers, 3), where each row represents
            [row_index, col_index, delay_index] corresponding to one scatterer.

    Notes:
        - This function performs the inverse operation of scatterer localization: 
          it maps known 3D scatterer positions back to their corresponding indices 
          (θ, φ, τ) in the CSI light spot domain.
        - The process involves two main steps:
            1. Computing the propagation delay τ of each scatterer based on geometric distances.
            2. Converting (θ, φ, τ) to discrete grid indices using `theta_phi_tau2light_spot_index`.
        - The computed indices can be used to highlight or visualize scatterer contributions 
          in the CSI-derived light spot map.
    """
    indices=[]
    taus=[np.zeros(len(scatterer_positions[i])) for i in range(len(scatterer_positions))]
    for i in range(len(Tx_positions)):
        for j in range(len(scatterer_positions[i])):
            taus[i][j]=(np.linalg.norm(np.reshape(Tx_positions[i],(3,)) - scatterer_positions[i][j])
                        + np.linalg.norm(np.reshape(Rx_positions[i],(3,)) - scatterer_positions[i][j])
                        - np.linalg.norm(Tx_positions[i] - Rx_positions[i])) / 3e8
    for i in range(len(scatterer_positions)):
        scatterer_pos=scatterer_positions[i]
        indices.append(np.zeros((len(scatterer_pos),3)))
        for j in range(len(scatterer_pos)):
            theta,phi=compute_AoD(np.squeeze(Tx_positions[i]),np.squeeze(scatterer_pos[j]),Tx_orientations[i])
            index=theta_phi_tau2light_spot_index(theta,phi,taus[i][j],num_row,num_col,delta_f,num_subcarrier)
            indices[i][j]=index
    return indices

def preprocess_complex_csi(sorted_csi):
    """
    Preprocess complex CSI by separating real and imaginary parts.
    Args:
        sorted_csi: ndarray, shape (L, num_rows, num_cols, num_subcarrier), dtype: complex64
    Returns:
        csi_realimag: ndarray, shape (2, L, num_rows, num_cols, num_subcarrier), dtype: float32
    """
    real_part = np.real(sorted_csi)
    imag_part = np.imag(sorted_csi)    
    csi_realimag = np.stack((real_part, imag_part), axis=0)
    return csi_realimag.astype(np.float32)

def AntennaFreq2AngleDelay(CSI, num_rows=4, num_cols=4):
    """
    Convert CSI from antenna-frequency domain to angle-delay domain.

    Args:
        CSI: np.ndarray, shape (n, 16, 64), complex64
        num_rows: number of antenna rows (default 4)
        num_cols: number of antenna columns (default 4)

    Returns:
        CSI_angle_delay: np.ndarray, shape (n, num_subcarriers, num_rows, num_cols), complex64
    """
    #print(CSI.shape)
    n, num_subcarriers, __  = CSI.shape
    #assert num_ant == num_rows * num_cols, "Antenna number mismatch!"

    CSI_angle_delay = np.zeros((n, num_subcarriers, num_rows, num_cols), dtype=np.complex64)

    for i in range(n):
        # reshape antenna dimension into 2D array (rows x cols)
        H_space_freq = CSI[i].reshape(num_subcarriers, num_rows, num_cols)

        # 2D FFT over antenna array (spatial → angular domain)
        H_angle_freq = np.fft.fft2(H_space_freq, axes=(1, 2))

        # 1D IFFT over frequency domain (frequency → delay domain)
        H_angle_delay = np.fft.ifft(H_angle_freq, axis=0)

        CSI_angle_delay[i] = H_angle_delay

    return CSI_angle_delay


def compute_CSI_from_one_path(Tx_ant_rows,
                              Tx_ant_cols,
                              num_subcarriers,
                              carrier_frequency,
                              bandwidth,
                              speed_of_light,
                              theta,
                              phi,
                              tau):                              
    center_lambda=speed_of_light/carrier_frequency
    d_row=0.5*center_lambda
    d_col=0.5*center_lambda
    f_0=carrier_frequency - bandwidth/2
    delta_f=bandwidth/num_subcarriers
    a_T_theta=np.array([np.exp(1j*(2*np.pi*ii*d_row*np.cos(theta)/center_lambda)) for ii in range(Tx_ant_rows)])
    a_T_phi=np.array([np.exp(1j*2*np.pi*jj*d_col*np.sin(phi)*np.sin(theta)/center_lambda) for jj in range(Tx_ant_cols)])
    a_T=np.outer(a_T_theta,a_T_phi)  #(Tx_ant_rows,Tx_ant_cols)
    delay_vector=[np.exp(-1j*2*np.pi*(f_0+nc*delta_f)*tau) for nc in range(num_subcarriers)]
    
    # path loss ~ 1/d^2, normalized

    path_loss = 1 / (1 + tau * 3e8)**2
    a = path_loss * (0.05 + 0.95 * np.random.rand()) * np.exp(1j * np.random.uniform(0, 2*np.pi))
    amplitude=np.transpose(a_T)*a
    h=[delay_vector[i]*amplitude for i in range(len(delay_vector))]
    return np.reshape(h,(num_subcarriers, Tx_ant_rows*Tx_ant_cols)), a


def reconstruct_CSI_from_scatterers_and_amplitudes(Tx_position,
                                                   scatter_positions,
                                                   Tx_orientation,
                                                   num_subcarriers,
                                                   Tx_ant_rows,
                                                   Tx_ant_cols,
                                                   carrier_frequency,
                                                   bandwidth,
                                                   taus,
                                                   speed_of_light=3e8):

    """Reconstruct the CSI matrix from scatterer positions and their amplitudes.

    Args:
        Tx_position (np.ndarray): The position of the transmitter (3,).
        scatter_positions (np.ndarray): The scatterer positions (num_scatterers, 3).
        amplitudes (np.ndarray): The complex amplitudes of the scatterers (num_scatterers,).
        Tx_orientation (np.ndarray): The orientation of the transmitter in Sionna form (3,).
        num_subcarriers (int): The number of subcarriers.
        Tx_ant_rows (int): The number of transmitter antenna rows.
        Tx_ant_cols (int): The number of transmitter antenna columns.
        carrier_frequency (float): The carrier frequency in Hz.
        bandwidth (float): The bandwidth in Hz.
        speed_of_light (float): The speed of light in m/s. Default is 3e8 m/s.

    Returns:
        np.ndarray: The reconstructed CSI matrix of shape (2, num_subcarriers, num_rows, num_cols, ).
    """
    #print(scatter_positions.shape)
    #print(amplitudes.shape)
    h=np.zeros((num_subcarriers, Tx_ant_rows*Tx_ant_cols), dtype=np.complex64)
    a_arr=[]
    for scatter_id in range(len(scatter_positions)):
        scatter_pos = scatter_positions[scatter_id]
        tau=taus[scatter_id]
        tx_angle = Tx_orientation
        theta, phi = compute_AoD(np.squeeze(Tx_position),np.squeeze(scatter_pos), np.squeeze(tx_angle))
        temp=compute_CSI_from_one_path(Tx_ant_rows,
                                     Tx_ant_cols,
                                     num_subcarriers,
                                     carrier_frequency,
                                     bandwidth,
                                     speed_of_light,
                                     theta,
                                     phi,
                                     tau)
        h+=temp[0]
        a_arr.append(temp[1])

    CSI = np.expand_dims(h,axis=0)
    CSI = AntennaFreq2AngleDelay(CSI, num_rows=Tx_ant_rows, num_cols=Tx_ant_cols)
    return CSI, np.array(a_arr)



def sample_rx(Tx_position, Rx_height_max, sample_radis, num_samples):
    """
    Sample receiver positions around a transmitter position.

    Args:
        Tx_position: list, shape (3,)  
        Rx_height_max: float, maximum height of the receiver  
        sample_radis: float, sampling radius
        num_samples: int, number of samples  

    Returns:
        positions: ndarray, shape (num_samples, 3)
    """
    Tx_position = np.array(Tx_position).squeeze()
    positions = np.zeros((num_samples, 3))
    for i in range(num_samples):
        angle = np.random.uniform(-np.pi/2, np.pi/2)
        distance = np.random.uniform(sample_radis/3, sample_radis)
        positions[i, 0] = Tx_position[0] + distance * np.cos(angle)
        positions[i, 1] = Tx_position[1] + distance * np.sin(angle)
        positions[i, 2] = np.random.uniform(1, Rx_height_max)
    return positions


def sample_scatterer(Tx_pos, Rx_positions, max_scatterer_num, scatterer_height_max):
    all_scatterers = []

    for Rx_pos in Rx_positions:
        sphere_center = (Tx_pos + Rx_pos) / 2
        radius = np.linalg.norm(Tx_pos - Rx_pos) 

        num_scatterers = np.random.randint(max(max_scatterer_num // 2, 1), max_scatterer_num + 1)

        scatterers = []
        for _ in range(num_scatterers):
            while True:
                point = np.random.uniform(-1, 1, 3)
                if np.linalg.norm(point) <= 1:
                    r = radius * (np.random.rand() ** (1/3))  
                    direction = point / np.linalg.norm(point)
                    scatterer = sphere_center + direction * r


                    scatterer[2] = np.clip(scatterer[2], 0, scatterer_height_max)


                    if np.linalg.norm(scatterer - Tx_pos) >= radius / 8:
                        scatterers.append(scatterer)
                        break  

        all_scatterers.append(scatterers)

    return all_scatterers


def main():
    save_path = "data/Your_Data.npy"
    if os.path.exists(save_path):
        try:
            all_result = np.load(save_path, allow_pickle=True).item()
        except Exception as e:
            print("Warning: failed to load existing file, creating new one.", e)
            all_result = {"CSI": [], "scatter_positions": [], "Tx_positions": [],
                        "Rx_positions": [], "Tx_orientations": [], "scatterer_indices": [], "amplitudes": []}
    else:
        all_result = {"CSI": [], "scatter_positions": [], "Tx_positions": [],
                    "Rx_positions": [], "Tx_orientations": [], "scatterer_indices": [], "amplitudes": []}
    max_scatterer_num=10
    scatterer_height_max=50
    num_row=64
    num_col=64
    Tx_pos=[-100,-150,32]
    Rx_num=1000
    Rx_pos=sample_rx(Tx_pos,Rx_height_max=30,sample_radis=100,num_samples=Rx_num)
    all_scatterers=sample_scatterer(Tx_pos,Rx_pos,max_scatterer_num,scatterer_height_max)

    taus=[np.zeros(len(all_scatterers[i])) for i in range(len(all_scatterers))]
    for i in range(len(Rx_pos)):
        for j in range(len(all_scatterers[i])):
            taus[i][j]=(np.linalg.norm(np.reshape(Tx_pos,(3,)) - all_scatterers[i][j])
                        + np.linalg.norm(np.reshape(Rx_pos[i],(3,)) - all_scatterers[i][j])
                        - np.linalg.norm(Tx_pos - Rx_pos[i])) / 3e8

    index=locate_scatterers_in_CSI(all_scatterers,np.tile(Tx_pos,(Rx_num,1)),Rx_pos,np.tile([0,0,0],(Rx_num,1)),num_row=num_row,num_col=num_col,delta_f=100e6/1024,num_subcarrier=1024)

    from tqdm import tqdm
    for i in tqdm(range(len(all_scatterers))):
        CSI,a_arr=reconstruct_CSI_from_scatterers_and_amplitudes(Tx_pos,
                                                       all_scatterers[i],
                                                       Tx_orientation=[0,0,0],
                                                       num_subcarriers=1024,
                                                       Tx_ant_cols=num_row,
                                                       Tx_ant_rows=num_col,
                                                       carrier_frequency=28e9,
                                                       bandwidth=100e6,
                                                       taus=taus[i])
        CSI=np.transpose(CSI,(0,2,3,1))
        CSI=preprocess_complex_csi(CSI)
        all_result["CSI"].append(CSI[:,:,:,:,0:65])
        all_result["scatter_positions"].append(all_scatterers[i])
        all_result["amplitudes"].append(a_arr)
        all_result["Tx_positions"].append(Tx_pos)
        all_result["Rx_positions"].append(Rx_pos[i])
        all_result["Tx_orientations"].append([0,0,0])
        all_result["scatterer_indices"].append(index[i])

    np.save(save_path,all_result,allow_pickle=True)

if __name__=="__main__":
    iterate_times=5
    for it in range(iterate_times):
        main()