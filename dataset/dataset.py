import torch
from torch.utils.data import Dataset, DataLoader

class ScattererDataset(Dataset):
    """Dataset for the saved GT sparse tensors and CSI"""

    def __init__(self, data_path, device, val_only=False, use_log_input=False):
        self.device = device
        self.val_only = val_only
        self.data = torch.load(data_path, map_location="cpu", weights_only=False)

        # deserialize sparse tensors
        self.GT_list = []
        for scale_idx in range(3):  # 3 scales: 1,0.5,0.25
            tensors = [torch.from_numpy(t) for t in self.data["GT"][scale_idx]]
            self.GT_list.append(tensors)


        self.CSI_list = [
                torch.tensor(csi, dtype=torch.float32) for csi in self.data["CSI"]
            ]
        self.scatter_pos_idx_list = [
            torch.tensor(spi, dtype=torch.float32)
            for spi in self.data["scatter_pos_index"]
        ]

        # If in validation mode, load additional data
        if self.val_only:
            self.Tx_positions = [
                torch.tensor(tx, dtype=torch.float32)
                for tx in self.data["Tx_positions"]
            ]
            self.Rx_positions = [
                torch.tensor(rx, dtype=torch.float32)
                for rx in self.data["Rx_positions"]
            ]
            # scatter_pos:  (N_i, 3), list of tensors
            self.scatter_pos = [
                torch.tensor(sp, dtype=torch.float32) for sp in self.data["scatter_pos"]
            ]
        else:
            self.Tx_positions = None
            self.Rx_positions = None
            self.scatter_pos = None

        self.length = len(self.CSI_list)

    def __getitem__(self, idx):
        GT0 = self.GT_list[0][idx]
        GT1 = self.GT_list[1][idx]
        GT2 = self.GT_list[2][idx]
        CSI = self.CSI_list[idx]
        SPI = self.scatter_pos_idx_list[idx]

        sample = {"GT": [GT0, GT1, GT2], "CSI": CSI, "SPI": SPI}

        if self.val_only:
            sample.update(
                {
                    "Tx_pos": self.Tx_positions[idx],
                    "Rx_pos": self.Rx_positions[idx],
                    "scatter_pos": self.scatter_pos[idx],  # shape: (N_i, 3)
                }
            )
        return sample

    def __len__(self):
        return self.length


def scatterer_collate_fn(batch):
    """Collate function for DataLoader. Handles both train and val modes."""
    GT_batch = []
    CSI_batch = []
    SPI_batch = []

    Tx_batch, Rx_batch, scatter_batch = [], [], []

    for b in batch:
        GT_batch.append(b["GT"])
        CSI_batch.append(b["CSI"])
        SPI_batch.append(b["SPI"])

        if "Tx_pos" in b:
            Tx_batch.append(b["Tx_pos"])
            Rx_batch.append(b["Rx_pos"])
            scatter_batch.append(b["scatter_pos"])

    result = {
        "GT": GT_batch,
        "CSI": torch.stack(CSI_batch, dim=0),
        "SPI": SPI_batch,
    }

    if Tx_batch:
        result.update(
            {
                "Tx_pos": torch.stack(Tx_batch, dim=0),
                "Rx_pos": torch.stack(Rx_batch, dim=0),
                "scatter_pos": scatter_batch,  # list of tensors
            }
        )

    return result


def create_scatterer_dataloader(
    path,
    batch_size,
    num_workers,
    device,
    val_only=False,
    datafilenames=None,
    use_log_input=False,
):
    filenames = (
        ["syth_data_train.pt", "syth_data_val.pt", "save_res_test.pt"]
        if not val_only
        else ["syth_data_amp_pred_val_20251118.pt"]
    )
    filenames = datafilenames if datafilenames is not None else filenames
    dataloaders = []

    for name in filenames:
        dataset = ScattererDataset(
            data_path=f"{path}/{name}",
            device=device,
            val_only=val_only,
            use_log_input=use_log_input,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True if "train" in name else False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=scatterer_collate_fn,
            drop_last=True,
        )
        dataloaders.append(loader)
    return dataloaders
