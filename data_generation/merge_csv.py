#!/usr/bin/env python3
"""
Merge ee_coords.csv and tracks.csv files in all subdirectories.

Usage:
    # With config file
    python merge_csv.py --config configs/my_config.yaml
    
    # With command line argument
    python merge_csv.py --base_dir /path/to/demos
"""

import os
import sys
import argparse
import pandas as pd
from pathlib import Path

def merge_in_all_folders(base_dir):
    """Merge ee_coords.csv and tracks.csv in all subdirectories."""
    for root, dirs, files in os.walk(base_dir):
        print(f"Checking folder: {root}")
        if "ee_coords.csv" in files and "tracks.csv" in files:
            print(f"Found both CSVs in: {root}")
            ee_path = os.path.join(root, "ee_coords.csv")
            tracks_path = os.path.join(root, "tracks.csv")
            output_path = os.path.join(root, "merged_coords.csv")

            try:
                # Load both CSVs
                ee_coords = pd.read_csv(ee_path)
                tracks = pd.read_csv(tracks_path)
                
                # Merge on the 'frame' column
                merged_df = pd.merge(ee_coords, tracks, on="frame", how="left")

                # Save merged CSV
                merged_df.to_csv(output_path, index=False)
                print(f"✅ Merged file saved to: {output_path}")
            except Exception as e:
                print(f"❌ Failed to merge in {root}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge ee_coords.csv and tracks.csv files in all subdirectories"
    )
    
    parser.add_argument(
        "--base_dir",
        type=str,
        help="Base directory containing demo folders"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML configuration file"
    )
    
    args = parser.parse_args()
    
    # Determine base_dir from config or CLI
    base_dir = None
    
    if args.config:
        try:
            from config_schema import load_config
            config = load_config(args.config)
            base_dir = config.merge_csv.base_dir
            print(f"Loaded base_dir from config: {base_dir}")
        except Exception as e:
            print(f"Warning: Failed to load config: {e}")
    
    # CLI argument overrides config
    if args.base_dir:
        base_dir = args.base_dir
    
    if not base_dir:
        parser.error("--base_dir is required (or provide --config with merge_csv.base_dir set)")
    
    # Run the merge
    merge_in_all_folders(base_dir)


if __name__ == "__main__":
    main()

