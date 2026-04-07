# A3D-UNet-Sense

A **3D UNet-based framework** for sensing and signal processing.

---

## 1. Environment Setup and Data Preparation

It is highly recommended to use an **independent virtual environment** (e.g., `venv` or `conda`) to avoid dependency conflicts and use the requirements.txt to create your venv.

```bash
pip install -r requirements.txt
```
To create a custom dataset, run DataGen/SynthesisDataGen.py followed by DataGen/TargetDataGen.py. You can adjust parameters such as Rx_num (number of samples) and max_scatterer_num (maximum number of scatterers) to suit your needs.
## 2. Training

### 1. Data Preparation

Organize your dataset files under the "data/" directory.

### 2. Configuration

Adjust the training parameters in: configs/train_config.json
### 3. Run Training

## 3. Validation
### 1. Configuration

Adjust validation settings in:

configs/val_config.json
### 2. Checkpoint

Ensure the "val_exp_dir" and the "checkpoint_path" in the val_config file correctly points to the trained model checkpoint.

### 3. Run Validation
## 4. Baseline Comparison

We use MUSIC as the baseline method.To run the baseline validation:

Navigate to the script: baseline/MUSIC/MUSIC_val.py

Run the script to evaluate the MUSIC baseline.

Note:
The validation dataset used for MUSIC is identical to the one used for A3D-UNet-Sense validation to ensure a fair comparison.