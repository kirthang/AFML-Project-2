"""
Complete Project Structure Creator
Run this script to create all necessary files and folders
"""

import os

def create_project_structure():
    """Create complete folder structure"""
    
    folders = [
        "data/raw",
        "data/processed",
        "checkpoints",
        "results/figures",
        "results/metrics",
        "src",
    ]
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"✓ Created: {folder}/")
    
    print("\n" + "="*60)
    print("PROJECT STRUCTURE CREATED SUCCESSFULLY")
    print("="*60)
    print("\nNext steps:")
    print("1. Place your CSV files in data/raw/:")
    print("   - crop_yield.csv (India data)")
    print("   - enhanced_canadian_farm_production_dataset.csv (Canada data)")
    print("\n2. Run: python src/01_preprocess_data.py")
    print("3. Run: python src/02_train_baseline.py")
    print("4. Run: python src/03_train_maml.py")
    print("5. Run: python src/04_visualize_results.py")
    print("\n" + "="*60)

if __name__ == "__main__":
    create_project_structure()