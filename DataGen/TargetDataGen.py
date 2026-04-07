import numpy as np
import json
import torch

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

def pos_idx2anchor_idx(pos_idx,num_row,num_col,num_delay):
    x,y,z=pos_idx
    anchor_x=[np.floor(x+0.5),np.floor(x+0.5)-1]
    anchor_y=[np.floor(y+0.5),np.floor(y+0.5)-1]
    anchor_z=[np.floor(z+0.5),np.floor(z+0.5)-1]
    if anchor_x[0]==num_row:
        anchor_x[0]=0
    elif anchor_x[0]==0:
        anchor_x[1]=num_row-1

    if anchor_y[0]==num_col:
        anchor_y[0]=0
    elif anchor_y[0]==0:
        anchor_y[1]=num_col-1
    
    if anchor_z[0]==num_delay:
        anchor_z=[anchor_z[1]]
    elif anchor_z[0]==0:
        anchor_z=[anchor_z[0]]
    output=[]
    for ii in anchor_x:
        for jj in anchor_y:
            for kk in anchor_z:
                output.append([ii,jj,kk])
    return np.array(output)

def get_offset(pos_idx,anchor_idx,num_row,num_col,num_delay):
    offset=pos_idx-anchor_idx
    if offset[0]>1.5:
        offset[0]-=num_row
    elif offset[0]<-0.5:
        offset[0]+=num_row

    if offset[1]>1.5:
        offset[1]-=num_col
    elif offset[1]<-0.5:
        offset[1]+=num_col

    if offset[2]>1.5:
        offset[2]-=num_delay
    elif offset[2]<-0.5:
        offset[2]+=num_delay
    return offset



def aggregate_scatterer_offset(scatterer_indices,num_row,num_col,left_num_delay,scaling_ratio):
    num_row_output = int(num_row * scaling_ratio)
    num_col_output = int(num_col * scaling_ratio)
    left_num_delay_output = int(left_num_delay * scaling_ratio)

    clean_scatterer_indices=[]
    for idx in range(len(scatterer_indices)):
        if scatterer_indices[idx][2] >= left_num_delay + 1 or scatterer_indices[idx][2] < 1:
            continue
        clean_scatterer_indices.append(scatterer_indices[idx])
    scatterer_indices=np.array(clean_scatterer_indices)

    anchor_indices=[]
    offset_list=[]
    idx_offset_dict={}
    for idx in range(len(scatterer_indices)):
        x=scatterer_indices[idx][0]*scaling_ratio
        y=scatterer_indices[idx][1]*scaling_ratio
        z=(scatterer_indices[idx][2]-1)*scaling_ratio
        anchor_idx=pos_idx2anchor_idx([x,y,z],num_row_output,num_col_output,left_num_delay_output)        
        for a_idx in anchor_idx:
            anchor_indices.append(a_idx)
            offset=get_offset([x,y,z],a_idx,num_row_output,num_col_output,left_num_delay_output)
            offset_list.append(offset)
            if tuple(a_idx) in idx_offset_dict:
                idx_offset_dict[tuple(a_idx)].append(offset)
            else:
                idx_offset_dict[tuple(a_idx)]=[]
                idx_offset_dict[tuple(a_idx)].append(offset)
    output_anchor_indices=[]
    output_offset_list=[]
    for key,value in idx_offset_dict.items():
        if len(idx_offset_dict[key])==1:
            output_anchor_indices.append(np.array(key))
            output_offset_list.append(value[0])
        else:
            output_anchor_indices.append(np.array(key))
            mean=np.zeros((3,))
            for offset in value:
                mean+=offset
            mean/=len(idx_offset_dict[key])
            output_offset_list.append(mean)
    
    return np.array([output_anchor_indices,output_offset_list])

def aggregate_scatterer_offset_with_amp(scatterer_indices, amplitudes, num_row, num_col, left_num_delay, scaling_ratio):
    num_row_output = int(num_row * scaling_ratio)
    num_col_output = int(num_col * scaling_ratio)
    left_num_delay_output = int(left_num_delay * scaling_ratio)

    clean_scatterer_indices = []
    clean_amps = []
    for idx in range(len(scatterer_indices)):
        if scatterer_indices[idx][2] >= left_num_delay + 1 or scatterer_indices[idx][2] < 1:
            continue
        clean_scatterer_indices.append(scatterer_indices[idx])
        clean_amps.append(amplitudes[idx])

    scatterer_indices = np.array(clean_scatterer_indices)
    amplitudes = np.array(clean_amps)
    phases = np.angle(amplitudes)     
    amplitudes = np.log(np.abs(amplitudes) + 1e-10)  

    idx_offset_dict = {}

    for idx in range(len(scatterer_indices)):
        x = scatterer_indices[idx][0] * scaling_ratio
        y = scatterer_indices[idx][1] * scaling_ratio
        z = (scatterer_indices[idx][2] - 1) * scaling_ratio

        # get anchor grid indices
        anchor_idx = pos_idx2anchor_idx([x, y, z], num_row_output, num_col_output, left_num_delay_output)

        # amplitude + phase
        amp = amplitudes[idx]
        ph = phases[idx]

        for a_idx in anchor_idx:
            anchor_idx_ext = np.concatenate([a_idx, [0, 0]]) 
            offset = get_offset([x, y, z], a_idx, num_row_output, num_col_output, left_num_delay_output)

            offset_ext = np.concatenate([offset, [amp, ph]])

            if tuple(a_idx) not in idx_offset_dict:
                idx_offset_dict[tuple(a_idx)] = []
            idx_offset_dict[tuple(a_idx)].append(offset_ext)

    output_anchor_indices = []
    output_offset_list = []

    for key, offsets in idx_offset_dict.items():
        key_ext = np.array(list(key) + [0, 0])  # [row, col, delay, 0, 0]
        if len(offsets) == 1:
            output_anchor_indices.append(key_ext)
            output_offset_list.append(offsets[0])
        else:
            mean = np.zeros((5,))
            for off in offsets:
                mean += off
            mean /= len(offsets)

            output_anchor_indices.append(key_ext)
            output_offset_list.append(mean)

    return np.array([output_anchor_indices, output_offset_list])
 

def aggregate_scatterer_index(scatterer_indices,num_row,num_col,left_num_delay,scaling_ratio):
    num_row_output = int(num_row * scaling_ratio)
    num_col_output = int(num_col * scaling_ratio)
    left_num_delay_output = int(left_num_delay * scaling_ratio)

    clean_scatterer_indices=[]
    for idx in range(len(scatterer_indices)):
        if scatterer_indices[idx][2] >= left_num_delay_output + 1 or scatterer_indices[idx][2] < 1:
            continue
        clean_scatterer_indices.append(scatterer_indices[idx])
    scatterer_indices=np.array(clean_scatterer_indices)    
    unique_coords = set()
    aggregated_indices = []
    for idx in range(len(scatterer_indices)):
        x = int(np.round(scatterer_indices[idx][0] * scaling_ratio))
        y = int(np.round(scatterer_indices[idx][1] * scaling_ratio))
        z = int(np.round((scatterer_indices[idx][2] - 1) * scaling_ratio))

        x = min(max(x, 0), num_row_output - 1)
        y = min(max(y, 0), num_col_output - 1)
        z = min(max(z, 0), left_num_delay_output - 1)
        coord = (x, y, z)
        if coord not in unique_coords:
            unique_coords.add(coord)
            aggregated_indices.append(coord)

    return np.array(aggregated_indices, dtype=np.float32)

def main_train_data_gen():
    data_path="data/Your_Train_Data.npy"
    data=np.load(data_path, allow_pickle=True)
    CSI=data.item().get("CSI")
    scatter_positions=data.item().get("scatter_positions")
    Tx_positions=data.item().get("Tx_positions")
    Rx_positions=data.item().get("Rx_positions")
    Tx_orientations=data.item().get("Tx_orientations")
    amplitudes=data.item().get("amplitudes")
    val=False
    enable_amp_pred=True
    indices=locate_scatterers_in_CSI(scatter_positions,Tx_positions,Rx_positions,Tx_orientations,64,64,100e6/1024,1024)

    save_res={"GT":[[],[],[]],"CSI":[],"scatter_pos_index":[]}
    if val:
        save_res["Tx_positions"]=[]
        save_res["Rx_positions"]=[]
        save_res["scatter_pos"]=[]
    if enable_amp_pred:
        save_res["amplitude"]=[]
        save_res["phase"]=[]
    from tqdm import tqdm
    for idx in tqdm(range(len(indices))):
        index=indices[idx]
        amplitude=amplitudes[idx]
        if not enable_amp_pred:
            save_groundtruth0=aggregate_scatterer_offset(index,64,64,64,1)
            save_groundtruth1=aggregate_scatterer_offset(index,64,64,64,0.5)
            save_groundtruth2=aggregate_scatterer_offset(index,64,64,64,0.25)
        else:
            save_groundtruth0=aggregate_scatterer_offset_with_amp(index,amplitude,64,64,64,1)
            save_groundtruth1=aggregate_scatterer_offset_with_amp(index,amplitude,64,64,64,0.5)
            save_groundtruth2=aggregate_scatterer_offset_with_amp(index,amplitude,64,64,64,0.25)
        save_CSI=CSI[idx][:,:,:,:,1:65]
        save_CSI=np.squeeze(save_CSI)
        save_res["GT"][0].append(save_groundtruth0)
        save_res["GT"][1].append(save_groundtruth1)
        save_res["GT"][2].append(save_groundtruth2)
        save_res["CSI"].append(save_CSI)
        save_res["scatter_pos_index"].append(index)
        if val:
            save_res["Tx_positions"].append(Tx_positions[idx])
            save_res["Rx_positions"].append(Rx_positions[idx])
            save_res["scatter_pos"].append(scatter_positions[idx])

        
    torch.save(save_res, data_path.replace(".npy",".pt"))

def main_val_data_gen():
    data=np.load("data/Your_Val_Data.npy", allow_pickle=True)
    CSI=data.item().get("CSI")
    scatter_positions=data.item().get("scatter_positions")
    Tx_positions=data.item().get("Tx_positions")
    Rx_positions=data.item().get("Rx_positions")
    Tx_orientations=data.item().get("Tx_orientations")
    indices=locate_scatterers_in_CSI(scatter_positions,Tx_positions,Rx_positions,Tx_orientations,64,64,100e6/1024,1024)


    save_res={"GT":[[],[],[]],"CSI":[],"scatter_pos_index":[],
              "Tx_positions":[],"Rx_positions":[],"scatter_pos":[]}

    for idx in range(len(indices)):
        index=indices[idx]
        save_groundtruth0=aggregate_scatterer_offset(index,64,64,64,1)
        save_groundtruth1=aggregate_scatterer_offset(index,64,64,64,0.5)
        save_groundtruth2=aggregate_scatterer_offset(index,64,64,64,0.25)
        save_CSI=CSI[idx][:,:,:,:,1:65]
        save_CSI=np.squeeze(save_CSI)
        save_res["GT"][0].append(save_groundtruth0)
        save_res["GT"][1].append(save_groundtruth1)
        save_res["GT"][2].append(save_groundtruth2)
        save_res["CSI"].append(save_CSI)
        save_res["scatter_pos_index"].append(index)
        save_res["Tx_positions"].append(Tx_positions[idx])
        save_res["Rx_positions"].append(Rx_positions[idx])
        save_res["scatter_pos"].append(scatter_positions[idx])
        
    torch.save(save_res, "DataGen/syth_data_music_val20251110.pt")



if __name__=="__main__":
    #main_train_data_gen()
    main_val_data_gen()



