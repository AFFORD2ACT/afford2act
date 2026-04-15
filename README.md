# Afford2Act Pipeline

A 6-step data collection, training, and inference pipeline for robot manipulation using affordance-based keypoint tracking and behavior cloning.

## Quick Start

### 1. Installation

Create the conda environment and install dependencies:

```bash
conda env create -f environment.yml
conda activate afford2act
```

### 2. Setup Configuration

Copy the default config and customize it for your setup:

```bash
cp configs/default_config.yaml configs/my_config.yaml
# Edit configs/my_config.yaml with your specific paths and model checkpoints
```

### 3. Run Pipeline

The `run_pipeline.py` script is the unified interface to the whole repository. It automatically manages dependencies and paths.

```bash
# Run full pipeline (from step 1 to 6)
python run_pipeline.py --config configs/my_config.yaml --step all

# Run specific steps
python run_pipeline.py --config configs/my_config.yaml --step track
python run_pipeline.py --config configs/my_config.yaml --step train
```

## Pipeline Steps

The pipeline consists of 6 core steps:

1.  **Data Collection** (`teleop/aruco_teleop.py`) - Teleoperate the robot using an ArUco marker to collect demonstration data.
2.  **Tracking Generation** (`data_generation/data_generation_batch.py`) - Generate dense keypoint tracking from collected images using CoTracker and DINO.
3.  **CSV Merging** (`data_generation/merge_csv.py`) - Merge end-effector telemetry and object tracking data into a single training set.
4.  **Model Training** (`data_generation/train_bc_ang.py`) - Train the Gated Transformer behavior cloning policy.
5.  **Reference Creation** (`data_generation/make_reference.py`) - Create a "reference pack" (ROI coordinates, anchors) for a specific task.
6.  **Live Inference** (`inference/inference_hardware_v2_with_action_window.py`) - Run the trained policy live on the hardware.

## Configuration

All parameters are managed via YAML files in the `configs/` directory.

- **data_collection**: Robot IP, camera settings, output paths.
- **tracking_generation**: Model checkpoints (OOAL, CoTracker), affordance masks.
- **training**: Transformer parameters (d_model, nhead), batch size, LR.
- **inference**: BC checkpoint, control frequency, visualization flags.

## Directory Structure

```
afford2act/
├── configs/             # YAML configuration files
├── data_generation/     # Offline processing & Training
│   ├── data_generation_batch.py
│   ├── merge_csv.py
│   ├── train_bc_ang.py
│   └── make_reference.py
├── inference/           # Real-time robot execution
│   └── inference_hardware_v2_with_action_window.py
├── teleop/              # Teleoperation & Robot Control
│   ├── aruco_teleop.py
│   └── urtde_controller2.py
├── OOAL/                # Affordance model submodule
├── co-tracker/          # CoTracker submodule
├── config_schema.py     # Configuration validation logic
├── run_pipeline.py      # Unified entry point
└── environment.yml      # Conda environment setup
```

## Advanced Usage

### Running Scripts Individually

If you need to run a script manually without `run_pipeline.py`, ensure your `PYTHONPATH` includes the root directory and relevant submodules:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd):$(pwd)/OOAL:$(pwd)/teleop
python data_generation/train_bc_ang.py --config configs/my_config.yaml
```

### Validation & Dry Run

Validate your config file without executing code:
```bash
python run_pipeline.py --config configs/my_config.yaml --step all --validate-only
```

See the exact commands that would be executed:
```bash
python run_pipeline.py --config configs/my_config.yaml --step all --dry-run
```

## Troubleshooting

-   **Path Issues**: Ensure all checkpoint paths in your YAML config are absolute paths or relative to the root directory.
-   **Submodules**: If submodules (`OOAL`, `co-tracker`) are empty, run `git submodule update --init --recursive`.
-   **Hardware Connection**: Verify the robot IP in your config matches the hardware's actual IP on the network.
