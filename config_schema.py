"""
Configuration schema and validation for the afford2act pipeline.

This module provides dataclasses for each pipeline stage and utilities
to load, validate, and merge YAML configurations with CLI overrides.
"""

import yaml
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from pathlib import Path
import argparse


@dataclass
class DataCollectionConfig:
    """Configuration for aruco_teleop.py - data collection step."""
    # Robot connection
    robot_hostname: str = "192.168.77.203"
    robot_ip: str = "192.168.77.22"
    robot_port: int = 30004
    control_hz: int = 100
    task: str = "hang"
    controller_type: str = "CARTESIAN_DELTA"
    max_delta: float = 0.1
    mock: int = 0
    
    # Camera settings
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    white_balance: int = 3800
    exposure: int = 125
    gain: int = 1
    
    # Output settings
    output_base_dir: str = "/media/amisha/PortableSSD/capture_outputs/processing_demos"
    task_name: str = "hold"
    save_frequency: int = 1
    
    # Control settings
    step_size: float = 0.005


@dataclass
class TrackingGenerationConfig:
    """Configuration for data_generation_batch.py - tracking generation step."""
    # Input/Output
    input_root: str = ""  # Required
    output_root: str = "outputs"
    
    # Model checkpoints
    aff_ckpt: str = ""  # Required
    cot_ckpt: str = ""  # Required
    
    # Affordance settings
    affs: List[str] = field(default_factory=lambda: ["hold"])
    mask_thresh: float = 0.1
    dilate: int = 1
    
    # Anchor/point settings
    initial_anchors: int = 100
    max_points: int = 15
    pad: int = 20
    
    # DINO settings
    stride: int = 8
    load_size: int = 112
    thresh: float = 0.0
    
    # Output
    out_gif: str = "tracked_online.gif"


@dataclass
class MergeCsvConfig:
    """Configuration for merge_csv.py - CSV merging step."""
    base_dir: str = ""  # Required - directory containing demo folders


@dataclass
class TrainingConfig:
    """Configuration for train_bc_ang.py - model training step."""
    # Data
    data_dir: str = ""  # Required
    num_demos: int = 40
    
    # Model architecture
    k_points: int = 19
    kp_window: int = 1
    action_window: int = 10
    d_model: int = 256
    nhead: int = 4
    layers: int = 3
    d_ff: int = 512
    
    # Training hyperparameters
    batch_size: int = 128
    epochs: int = 1000
    learning_rate: float = 5.0e-5
    val_frac: float = 0.1
    
    # Regularization
    lambda_entropy: float = 0.0
    lambda_tv: float = 0.0
    temperature: float = 1.0
    mask_percentage: float = 0.0
    global_xy_jitter_std: float = 0.0
    
    # Output
    save_dir: str = "models"


@dataclass
class ReferenceCreationConfig:
    """Configuration for make_reference.py - reference pack creation step."""
    # Input/Output
    input: str = ""  # Required - reference image file or folder
    out_dir: str = ""  # Required - where to save reference pack
    
    # Model checkpoint
    aff_ckpt: str = ""  # Required
    
    # Affordance settings
    affs: List[str] = field(default_factory=lambda: ["hold"])
    mask_thresh: float = 0.1
    dilate: int = 1
    
    # Anchor settings
    initial_anchors: int = 100
    max_points: int = 15
    pad: int = 20
    
    # DINO settings
    stride: int = 8
    load_size: int = 112
    thresh: float = 0.0


@dataclass
class InferenceConfig:
    """Configuration for inference_hardware_v2_with_action_window.py - live inference step."""
    # Model checkpoints and reference
    ref_dir: str = ""  # Required
    aff_ckpt: str = ""  # Required
    cot_ckpt: str = ""  # Required
    bc_ckpt: str = ""  # Required
    
    # Runtime settings
    num_anchors: int = 15
    gate_to_ref_anchors: bool = False
    anchor_tol: float = 20.0
    
    # Affordance settings
    affs: List[str] = field(default_factory=lambda: ["hold"])
    mask_thresh: float = 0.6
    dilate: int = 0
    pad: int = 20
    
    # Robust affordance
    robust: bool = True
    keep_frac: float = 0.10
    
    # Camera and control
    width: int = 1280
    height: int = 720
    control_hz: int = 10
    
    # Attention visualization
    show_attn: bool = False
    attn_mode: str = "last"  # "last" or "mean"
    attn_alpha: float = 0.55
    attn_rmin: int = 5
    attn_rmax: int = 18
    attn_topk: int = 0
    
    # Output
    out_dir: str = "outputs_infer"
    device: str = "cuda"


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    data_collection: DataCollectionConfig = field(default_factory=DataCollectionConfig)
    tracking_generation: TrackingGenerationConfig = field(default_factory=TrackingGenerationConfig)
    merge_csv: MergeCsvConfig = field(default_factory=MergeCsvConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    reference_creation: ReferenceCreationConfig = field(default_factory=ReferenceCreationConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def load_config(config_path: str) -> PipelineConfig:
    """Load pipeline configuration from YAML file."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        data = yaml.safe_load(f)
    
    if data is None:
        data = {}
    
    # Create config objects from YAML data
    config = PipelineConfig(
        data_collection=DataCollectionConfig(**data.get('data_collection', {})),
        tracking_generation=TrackingGenerationConfig(**data.get('tracking_generation', {})),
        merge_csv=MergeCsvConfig(**data.get('merge_csv', {})),
        training=TrainingConfig(**data.get('training', {})),
        reference_creation=ReferenceCreationConfig(**data.get('reference_creation', {})),
        inference=InferenceConfig(**data.get('inference', {}))
    )
    
    return config


def validate_config(config: PipelineConfig, step: Optional[str] = None) -> bool:
    """
    Validate pipeline configuration.
    
    Args:
        config: Pipeline configuration to validate
        step: Specific step to validate (None = validate all)
    
    Returns:
        True if valid, raises ValueError if invalid
    """
    errors = []
    
    def check_step(step_name: str, step_config: Any, required_fields: List[str]):
        for field_name in required_fields:
            value = getattr(step_config, field_name)
            if not value or value == "":
                errors.append(f"{step_name}.{field_name} is required")
    
    if step is None or step == "track":
        check_step("tracking_generation", config.tracking_generation, 
                  ["input_root", "aff_ckpt", "cot_ckpt"])
    
    if step is None or step == "merge":
        check_step("merge_csv", config.merge_csv, ["base_dir"])
    
    if step is None or step == "train":
        check_step("training", config.training, ["data_dir"])
    
    if step is None or step == "reference":
        check_step("reference_creation", config.reference_creation, 
                  ["input", "out_dir", "aff_ckpt"])
    
    if step is None or step == "inference":
        check_step("inference", config.inference, 
                  ["ref_dir", "aff_ckpt", "cot_ckpt", "bc_ckpt"])
    
    if errors:
        raise ValueError("Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors))
    
    return True


def merge_config_with_args(config: Any, args: argparse.Namespace) -> Any:
    """
    Merge configuration with command-line arguments.
    CLI arguments take precedence over config values.
    
    Args:
        config: Configuration dataclass instance
        args: Parsed command-line arguments
    
    Returns:
        Updated configuration with CLI overrides applied
    """
    args_dict = vars(args)
    config_dict = asdict(config)
    
    # Update config with non-None CLI arguments
    for key, value in args_dict.items():
        if value is not None and key in config_dict:
            setattr(config, key, value)
    
    return config


def save_config(config: PipelineConfig, output_path: str):
    """Save pipeline configuration to YAML file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    config_dict = asdict(config)
    
    with open(output_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)


if __name__ == "__main__":
    # Example usage
    config = PipelineConfig()
    print("Default configuration created successfully")
    
    # Save example config
    save_config(config, "configs/default_config.yaml")
    print("Saved default config to configs/default_config.yaml")
