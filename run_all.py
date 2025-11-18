"""
run_all.py
Master script to run the complete pipeline
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors"""
    print("\n" + "="*70)
    print(f"STEP: {description}")
    print("="*70)
    print(f"Running: {command}\n")
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            text=True,
            capture_output=False
        )
        print(f"\n✓ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error in {description}")
        print(f"Error: {e}")
        return False


def check_data_files():
    """Check if required data files exist"""
    print("\n" + "="*70)
    print("CHECKING DATA FILES")
    print("="*70)
    
    india_file = Path("data/raw/crop_yield.csv")
    canada_file = Path("data/raw/enhanced_canadian_farm_production_dataset.csv")
    
    if not india_file.exists():
        print(f"❌ Missing: {india_file}")
        print("   Please place the India dataset in data/raw/")
        return False
    else:
        print(f"✓ Found: {india_file}")
    
    if not canada_file.exists():
        print(f"❌ Missing: {canada_file}")
        print("   Please place the Canada dataset in data/raw/")
        return False
    else:
        print(f"✓ Found: {canada_file}")
    
    print("\n✓ All required data files present!")
    return True


def main():
    print("="*70)
    print("CLIMATE-ADAPTIVE CROP YIELD PREDICTION")
    print("Complete Pipeline Execution")
    print("="*70)
    
    # Check if data files exist
    if not check_data_files():
        print("\n⚠️  Please add the required CSV files before running.")
        print("\nRequired files:")
        print("  1. data/raw/crop_yield.csv (India)")
        print("  2. data/raw/enhanced_canadian_farm_production_dataset.csv (Canada)")
        return
    
    # Pipeline steps
    steps = [
        ("python src/01_preprocess_data.py", "Data Preprocessing"),
        ("python src/02_train_baseline.py", "Baseline Model Training"),
        ("python src/03_train_maml.py", "Meta-Learning Training & Canada Testing"),
        ("python src/04_visualize_results.py", "Results Visualization"),
    ]
    
    # Run each step
    for i, (command, description) in enumerate(steps, 1):
        print(f"\n{'#'*70}")
        print(f"# PIPELINE STEP {i}/{len(steps)}")
        print(f"{'#'*70}")
        
        success = run_command(command, description)
        
        if not success:
            print(f"\n❌ Pipeline stopped at step {i}")
            print(f"   Fix the error and try again.")
            return
    
    # Final summary
    print("\n" + "="*70)
    print("🎉 COMPLETE PIPELINE EXECUTED SUCCESSFULLY! 🎉")
    print("="*70)
    print("\nGenerated outputs:")
    print("\n📁 Models:")
    print("   • checkpoints/baseline_best.pt")
    print("   • checkpoints/meta_model_final.pt")
    print("\n📊 Visualizations:")
    print("   • results/figures/baseline_training_history.png")
    print("   • results/figures/meta_training_progress.png")
    print("   • results/figures/canada_adaptation.png")
    print("   • results/figures/meta_learning_concept.png")
    print("\n📄 Reports:")
    print("   • results/metrics/baseline_history.json")
    print("   • results/metrics/meta_learning_results.json")
    print("   • results/metrics/summary_report.txt")
    print("\n" + "="*70)
    print("Check the results folder for detailed analysis!")
    print("="*70)


if __name__ == "__main__":
    main()