# Afford2Act Pipeline

A 7-step data collection, training, and inference pipeline for robot manipulation using affordance-based keypoint tracking and behavior cloning.

## Quick Start

### 1. Setup Configuration

Copy the example config and customize it for your setup:

```bash
cp configs/example_pipeline.yaml configs/my_config.yaml
# Edit configs/my_config.yaml with your paths and settings
```

### 2. Run Pipeline

```bash
# Run full pipeline
python run_pipeline.py --config configs/my_config.yaml --step all

# Or run individual steps
python run_pipeline.py --config configs/my_config.yaml --step track
python run_pipeline.py --config configs/my_config.yaml --step train
```

## Pipeline Steps

The pipeline consists of 7 steps:

1. **Data Collection** (`aruco_teleop.py`) - Teleoperate robot to collect demonstration data
2. **Tracking Generation** (`data_generation_batch.py`) - Generate object tracking from collected images
3. **CSV Merging** (`merge_csv.py`) - Merge end-effector and object tracking data
4. **Model Training** (`train_bc_ang.py`) - Train behavior cloning policy
5. **Reference Creation** (`make_reference.py`) - Create reference pack for inference
6. **Live Inference** (`inference_hardware_v2_with_action_window.py`) - Run trained policy on robot

## Configuration

All pipeline parameters are configured via YAML files. See `configs/example_pipeline.yaml` for a comprehensive example with documentation.

### Key Configuration Sections

- **data_collection**: Robot connection, camera settings, output paths
- **tracking_generation**: Model checkpoints, affordance settings, DINO parameters
- **merge_csv**: Input/output directories
- **training**: Model architecture, training hyperparameters
- **reference_creation**: Affordance settings, anchor parameters
- **inference**: Model checkpoints, control settings, visualization options

### CLI Override

All scripts support both config files AND command-line arguments. CLI arguments override config values:

```bash
# Use config file
python data_generation_batch.py --config configs/my_config.yaml

# Override specific parameters
python data_generation_batch.py --config configs/my_config.yaml --mask_thresh 0.2
```

## Individual Script Usage

### Data Collection
```bash
python aruco_teleop.py
# Currently requires manual execution - config support coming soon
```

### Tracking Generation
```bash
python data_generation_batch.py \
  --input_root /path/to/collected/data \
  --output_root outputs \
  --aff_ckpt /path/to/affordance/checkpoint \
  --cot_ckpt /path/to/cotracker/checkpoint
```

### CSV Merging
```bash
python merge_csv.py --base_dir /path/to/demos
```

### Model Training
```bash
python train_bc_ang.py \
  --dir /path/to/merged/data \
  --num_demos 40 \
  --save_dir models
```

### Reference Creation
```bash
python make_reference.py \
  --input /path/to/reference/image \
  --out_dir reference_pack \
  --aff_ckpt /path/to/affordance/checkpoint
```

### Live Inference
```bash
python inference_hardware_v2_with_action_window.py \
  --ref_dir reference_pack \
  --aff_ckpt /path/to/affordance/checkpoint \
  --cot_ckpt /path/to/cotracker/checkpoint \
  --bc_ckpt models/best_bc_model.pt
```

## Troubleshooting

### NumPy 2.0 Compatibility
All scripts have been updated to use `np.ptp()` instead of the deprecated `ndarray.ptp()` method.

### Config Validation
Validate your config file without running:
```bash
python run_pipeline.py --config configs/my_config.yaml --step all --validate-only
```

### Dry Run
See what would be executed without actually running:
```bash
python run_pipeline.py --config configs/my_config.yaml --step all --dry-run
```

## Requirements

- Python 3.8+
- PyTorch
- OpenCV
- PyRealSense2
- CoTracker
- OOAL (affordance model)
- UR robot control libraries

## Directory Structure

```
ur_env/
├── configs/
│   └── example_pipeline.yaml    # Example configuration
├── config_schema.py              # Configuration validation
├── run_pipeline.py               # Unified pipeline runner
├── aruco_teleop.py              # Step 1: Data collection
├── data_generation_batch.py     # Step 2: Tracking generation
├── merge_csv.py                 # Step 3: CSV merging
├── train_bc_ang.py              # Step 4: Model training
├── make_reference.py            # Step 5: Reference creation
└── inference_hardware_v2_with_action_window.py  # Step 6: Inference
```
