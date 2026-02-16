#!/usr/bin/env python3
"""
Unified pipeline runner for the afford2act workflow.

This script orchestrates the 7-step pipeline:
1. Data collection (aruco_teleop.py)
2. Tracking generation (data_generation_batch.py)
3. CSV merging (merge_csv.py)
4. Model training (train_bc_ang.py)
5. Reference creation (make_reference.py)
6. Live inference (inference_hardware_v2_with_action_window.py)

Usage:
    # Run full pipeline
    python run_pipeline.py --config configs/my_config.yaml --step all
    
    # Run specific step
    python run_pipeline.py --config configs/my_config.yaml --step train
    
    # Dry run to see what would be executed
    python run_pipeline.py --config configs/my_config.yaml --step all --dry-run
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional
import os

from config_schema import load_config, validate_config, PipelineConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PipelineRunner:
    """Orchestrates the afford2act pipeline execution."""
    
    STEPS = {
        'collect': 'Data Collection',
        'track': 'Tracking Generation',
        'merge': 'CSV Merging',
        'train': 'Model Training',
        'reference': 'Reference Creation',
        'inference': 'Live Inference'
    }
    
    def __init__(self, config: PipelineConfig, dry_run: bool = False):
        self.config = config
        self.dry_run = dry_run
        self.script_dir = Path(__file__).parent
    
    def run_command(self, cmd: List[str], step_name: str) -> bool:
        """
        Execute a command and handle errors.
        
        Args:
            cmd: Command and arguments as list
            step_name: Name of the step for logging
        
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"{'[DRY RUN] ' if self.dry_run else ''}Running {step_name}...")
        logger.info(f"Command: {' '.join(cmd)}")
        
        if self.dry_run:
            return True
        
        # Prepare environment with correct PYTHONPATH
        env = os.environ.copy()
        pythonpath = env.get("PYTHONPATH", "")
        root_dir = str(self.script_dir)
        ooal_dir = str(self.script_dir / "OOAL")
        teleop_dir = str(self.script_dir / "teleop")
        
        if pythonpath:
            env["PYTHONPATH"] = f"{root_dir}:{ooal_dir}:{teleop_dir}:{pythonpath}"
        else:
            env["PYTHONPATH"] = f"{root_dir}:{ooal_dir}:{teleop_dir}"

        try:
            result = subprocess.run(
                cmd,
                cwd=self.script_dir,
                env=env,
                check=True,
                capture_output=False,
                text=True
            )
            logger.info(f"✓ {step_name} completed successfully")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"✗ {step_name} failed with exit code {e.returncode}")
            return False
        except FileNotFoundError:
            logger.error(f"✗ Script not found for {step_name}: {cmd[1]}")
            return False
    
    def step_collect(self) -> bool:
        """Step 1: Data collection with aruco_teleop.py"""
        cfg = self.config.data_collection
        
        # Note: aruco_teleop.py needs to be refactored to accept config
        # For now, this is a placeholder
        logger.warning("Data collection step requires manual execution of aruco_teleop.py")
        logger.info(f"  Output will be in: {cfg.output_base_dir}")
        return True
    
    def step_track(self) -> bool:
        """Step 2: Tracking generation with data_generation_batch.py"""
        cfg = self.config.tracking_generation
        
        cmd = [
            sys.executable,
            "data_generation/data_generation_batch.py",
            "--input_root", cfg.input_root,
            "--output_root", cfg.output_root,
            "--aff_ckpt", cfg.aff_ckpt,
            "--cot_ckpt", cfg.cot_ckpt,
            "--affs", *cfg.affs,
            "--mask_thresh", str(cfg.mask_thresh),
            "--dilate", str(cfg.dilate),
            "--initial_anchors", str(cfg.initial_anchors),
            "--max_points", str(cfg.max_points),
            "--pad", str(cfg.pad),
            "--stride", str(cfg.stride),
            "--load_size", str(cfg.load_size),
            "--thresh", str(cfg.thresh),
            "--out_gif", cfg.out_gif
        ]
        
        return self.run_command(cmd, "Tracking Generation")
    
    def step_merge(self) -> bool:
        """Step 3: CSV merging with merge_csv.py"""
        cfg = self.config.merge_csv
        
        cmd = [
            sys.executable,
            "data_generation/merge_csv.py",
            "--base_dir", cfg.base_dir
        ]
        
        return self.run_command(cmd, "CSV Merging")
    
    def step_train(self) -> bool:
        """Step 4: Model training with train_bc_ang.py"""
        cfg = self.config.training
        
        cmd = [
            sys.executable,
            "data_generation/train_bc_ang.py",
            "--dir", cfg.data_dir,
            "--k_points", str(cfg.k_points),
            "--batch_size", str(cfg.batch_size),
            "--learning_rate", str(cfg.learning_rate),
            "--num_demos", str(cfg.num_demos),
            "--save_dir", cfg.save_dir
        ]
        
        return self.run_command(cmd, "Model Training")
    
    def step_reference(self) -> bool:
        """Step 5: Reference creation with make_reference.py"""
        cfg = self.config.reference_creation
        
        cmd = [
            sys.executable,
            "data_generation/make_reference.py",
            "--input", cfg.input,
            "--out_dir", cfg.out_dir,
            "--aff_ckpt", cfg.aff_ckpt,
            "--affs", *cfg.affs,
            "--mask_thresh", str(cfg.mask_thresh),
            "--dilate", str(cfg.dilate),
            "--initial_anchors", str(cfg.initial_anchors),
            "--max_points", str(cfg.max_points),
            "--pad", str(cfg.pad),
            "--stride", str(cfg.stride),
            "--load_size", str(cfg.load_size),
            "--thresh", str(cfg.thresh)
        ]
        
        return self.run_command(cmd, "Reference Creation")
    
    def step_inference(self) -> bool:
        """Step 6: Live inference with inference_hardware_v2_with_action_window.py"""
        cfg = self.config.inference
        
        cmd = [
            sys.executable,
            "inference/inference_hardware_v2_with_action_window.py",
            "--ref_dir", cfg.ref_dir,
            "--aff_ckpt", cfg.aff_ckpt,
            "--cot_ckpt", cfg.cot_ckpt,
            "--bc_ckpt", cfg.bc_ckpt,
            "--num_anchors", str(cfg.num_anchors),
            "--affs", *cfg.affs,
            "--mask_thresh", str(cfg.mask_thresh),
            "--dilate", str(cfg.dilate),
            "--pad", str(cfg.pad),
            "--width", str(cfg.width),
            "--height", str(cfg.height),
            "--control_hz", str(cfg.control_hz),
            "--out_dir", cfg.out_dir,
            "--device", cfg.device
        ]
        
        # Add optional flags
        if cfg.gate_to_ref_anchors:
            cmd.append("--gate_to_ref_anchors")
        if cfg.robust:
            cmd.extend(["--robust"])
        if cfg.show_attn:
            cmd.extend([
                "--show_attn",
                "--attn_mode", cfg.attn_mode,
                "--attn_alpha", str(cfg.attn_alpha),
                "--attn_rmin", str(cfg.attn_rmin),
                "--attn_rmax", str(cfg.attn_rmax),
                "--attn_topk", str(cfg.attn_topk)
            ])
        
        return self.run_command(cmd, "Live Inference")
    
    def run_step(self, step: str) -> bool:
        """Run a specific pipeline step."""
        step_methods = {
            'collect': self.step_collect,
            'track': self.step_track,
            'merge': self.step_merge,
            'train': self.step_train,
            'reference': self.step_reference,
            'inference': self.step_inference
        }
        
        if step not in step_methods:
            logger.error(f"Unknown step: {step}")
            return False
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Step: {self.STEPS[step]}")
        logger.info(f"{'='*60}\n")
        
        return step_methods[step]()
    
    def run_all(self) -> bool:
        """Run all pipeline steps in sequence."""
        steps = ['collect', 'track', 'merge', 'train', 'reference', 'inference']
        
        for step in steps:
            if not self.run_step(step):
                logger.error(f"Pipeline failed at step: {step}")
                return False
        
        logger.info("\n" + "="*60)
        logger.info("✓ Full pipeline completed successfully!")
        logger.info("="*60)
        return True


def main():
    parser = argparse.ArgumentParser(
        description="Unified pipeline runner for afford2act",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python run_pipeline.py --config configs/my_config.yaml --step all
  
  # Run specific step
  python run_pipeline.py --config configs/my_config.yaml --step train
  
  # Dry run
  python run_pipeline.py --config configs/my_config.yaml --step all --dry-run
  
Available steps:
  collect    - Data collection (aruco_teleop.py)
  track      - Tracking generation (data_generation_batch.py)
  merge      - CSV merging (merge_csv.py)
  train      - Model training (train_bc_ang.py)
  reference  - Reference creation (make_reference.py)
  inference  - Live inference (inference_hardware_v2_with_action_window.py)
  all        - Run all steps in sequence
        """
    )
    
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML configuration file"
    )
    
    parser.add_argument(
        "--step",
        required=True,
        choices=['collect', 'track', 'merge', 'train', 'reference', 'inference', 'all'],
        help="Pipeline step to run"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be executed without running"
    )
    
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate configuration and exit"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    try:
        logger.info(f"Loading configuration from: {args.config}")
        config = load_config(args.config)
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return 1
    
    # Validate configuration
    try:
        step_to_validate = None if args.step == 'all' else args.step
        validate_config(config, step=step_to_validate)
        logger.info("✓ Configuration validated successfully")
        
        if args.validate_only:
            return 0
    except ValueError as e:
        logger.error(f"Configuration validation failed: {e}")
        return 1
    
    # Run pipeline
    runner = PipelineRunner(config, dry_run=args.dry_run)
    
    if args.step == 'all':
        success = runner.run_all()
    else:
        success = runner.run_step(args.step)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
