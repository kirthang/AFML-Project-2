"""
01_preprocess_data.py
Preprocesses India and Canada crop yield datasets into unified format
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def load_india_data(filepath):
    """Load and preprocess India dataset"""
    print("Loading India data...")
    df = pd.read_csv(filepath)
    
    # Rename columns to standard format
    df = df.rename(columns={
        'Crop_Year': 'year',
        'State': 'region',
        'Crop': 'crop_type',
        'Season': 'season',
        'Area': 'area_hectares',
        'Production': 'production_tonnes',
        'Yield': 'yield_target'
    })
    
    # Add country identifier
    df['country'] = 'India'
    
    # Handle missing values
    df = df.dropna(subset=['yield_target'])
    df['yield_target'] = pd.to_numeric(df['yield_target'], errors='coerce')
    df = df[df['yield_target'] > 0]
    
    # Create synthetic weather features (since not in original data)
    # In real scenario, you'd merge with actual weather data
    np.random.seed(42)
    df['avg_temperature_c'] = np.random.uniform(20, 35, len(df))
    df['avg_rainfall_mm'] = np.random.uniform(500, 2000, len(df))
    
    # Ensure area and production are numeric
    df['area_hectares'] = pd.to_numeric(df['area_hectares'], errors='coerce')
    df['production_tonnes'] = pd.to_numeric(df['production_tonnes'], errors='coerce')
    
    print(f"  Loaded {len(df)} records from India")
    return df

def load_canada_data(filepath):
    """Load and preprocess Canada dataset"""
    print("Loading Canada data...")
    df = pd.read_csv(filepath)
    
    # Rename columns to standard format
    df = df.rename(columns={
        'province': 'region',
        'average_yield_kg_per_hectare': 'yield_kg_per_hectare',
        'seeded_area_hectares': 'area_hectares',
        'total_production_tonnes': 'production_tonnes'
    })
    
    # Convert yield to tonnes per hectare (to match India)
    df['yield_target'] = df['yield_kg_per_hectare'] / 1000.0
    
    # Add country identifier
    df['country'] = 'Canada'
    
    # Handle missing values
    df = df.dropna(subset=['yield_target'])
    df['yield_target'] = pd.to_numeric(df['yield_target'], errors='coerce')
    df = df[df['yield_target'] > 0]
    
    # Fill missing weather data with median
    if 'avg_temperature_c' in df.columns:
        df['avg_temperature_c'].fillna(df['avg_temperature_c'].median(), inplace=True)
    if 'avg_rainfall_mm' in df.columns:
        df['avg_rainfall_mm'].fillna(df['avg_rainfall_mm'].median(), inplace=True)
    
    print(f"  Loaded {len(df)} records from Canada")
    return df

def create_unified_dataset(india_df, canada_df):
    """Merge and create unified dataset with common features"""
    print("\nCreating unified dataset...")
    
    # Select common columns
    common_cols = ['year', 'region', 'crop_type', 'country', 'yield_target',
                   'area_hectares', 'production_tonnes', 'avg_temperature_c', 
                   'avg_rainfall_mm']
    
    # Ensure columns exist
    for col in common_cols:
        if col not in india_df.columns:
            india_df[col] = 0
        if col not in canada_df.columns:
            canada_df[col] = 0
    
    india_df = india_df[common_cols]
    canada_df = canada_df[common_cols]
    
    # Combine datasets
    df = pd.concat([india_df, canada_df], axis=0, ignore_index=True)
    
    # Clean data
    df = df.dropna(subset=['yield_target', 'year', 'region'])
    df = df[df['yield_target'] > 0]
    
    # Encode categorical variables
    le_region = LabelEncoder()
    le_crop = LabelEncoder()
    le_country = LabelEncoder()
    
    df['region_encoded'] = le_region.fit_transform(df['region'].astype(str))
    df['crop_encoded'] = le_crop.fit_transform(df['crop_type'].astype(str))
    df['country_encoded'] = le_country.fit_transform(df['country'])
    
    # Create time-based features
    df['year_normalized'] = (df['year'] - df['year'].min()) / (df['year'].max() - df['year'].min())
    
    print(f"  Total unified records: {len(df)}")
    print(f"  Countries: {df['country'].unique()}")
    print(f"  Regions: {df['region'].nunique()}")
    print(f"  Crops: {df['crop_type'].nunique()}")
    print(f"  Year range: {df['year'].min()} - {df['year'].max()}")
    
    return df, le_region, le_crop, le_country

def create_sequences(df, seq_len=5):
    """
    Create sequences for time-series prediction
    Groups by (country, region, crop_type) and creates sequences
    """
    print(f"\nCreating sequences (seq_len={seq_len})...")
    
    # Sort by time
    df = df.sort_values(['country', 'region', 'crop_type', 'year'])
    
    sequences = []
    statics = []
    labels = []
    metadata = []
    
    # Dynamic features (time-varying)
    dynamic_features = ['avg_temperature_c', 'avg_rainfall_mm', 
                       'area_hectares', 'production_tonnes', 'year_normalized']
    
    # Static features (fixed per region/crop)
    static_features = ['region_encoded', 'crop_encoded', 'country_encoded']
    
    # Group by region and crop
    grouped = df.groupby(['country', 'region', 'crop_type'])
    
    for (country, region, crop), group in grouped:
        if len(group) < seq_len + 1:
            continue
        
        group = group.sort_values('year')
        
        # Create sliding windows
        for i in range(len(group) - seq_len):
            seq_data = group.iloc[i:i+seq_len]
            target_data = group.iloc[i+seq_len]
            
            # Extract features
            dyn_seq = seq_data[dynamic_features].values.astype(np.float32)
            static_vec = target_data[static_features].values.astype(np.float32)
            target = target_data['yield_target']
            
            sequences.append(dyn_seq)
            statics.append(static_vec)
            labels.append(target)
            metadata.append({
                'country': country,
                'region': region,
                'crop': crop,
                'year': target_data['year']
            })
    
    sequences = np.array(sequences)
    statics = np.array(statics)
    labels = np.array(labels)
    
    print(f"  Created {len(sequences)} sequences")
    print(f"  Sequence shape: {sequences.shape}")
    print(f"  Static shape: {statics.shape}")
    
    return sequences, statics, labels, metadata

def normalize_features(sequences, statics):
    """Normalize features using StandardScaler"""
    print("\nNormalizing features...")
    
    # Normalize dynamic sequences
    B, T, F = sequences.shape
    sequences_reshaped = sequences.reshape(-1, F)
    
    scaler_dynamic = StandardScaler()
    sequences_normalized = scaler_dynamic.fit_transform(sequences_reshaped)
    sequences_normalized = sequences_normalized.reshape(B, T, F)
    
    # Normalize static features
    scaler_static = StandardScaler()
    statics_normalized = scaler_static.fit_transform(statics)
    
    print("  ✓ Features normalized")
    
    return sequences_normalized, statics_normalized, scaler_dynamic, scaler_static

def split_by_country(sequences, statics, labels, metadata):
    """Split data: India for training, Canada for testing adaptation"""
    print("\nSplitting data by country...")
    
    india_idx = [i for i, m in enumerate(metadata) if m['country'] == 'India']
    canada_idx = [i for i, m in enumerate(metadata) if m['country'] == 'Canada']
    
    # India: train/val split
    np.random.seed(42)
    np.random.shuffle(india_idx)
    
    split_point = int(0.8 * len(india_idx))
    train_idx = india_idx[:split_point]
    val_idx = india_idx[split_point:]
    
    # Prepare splits
    train_data = {
        'sequences': sequences[train_idx],
        'statics': statics[train_idx],
        'labels': labels[train_idx],
        'metadata': [metadata[i] for i in train_idx]
    }
    
    val_data = {
        'sequences': sequences[val_idx],
        'statics': statics[val_idx],
        'labels': labels[val_idx],
        'metadata': [metadata[i] for i in val_idx]
    }
    
    test_data = {
        'sequences': sequences[canada_idx],
        'statics': statics[canada_idx],
        'labels': labels[canada_idx],
        'metadata': [metadata[i] for i in canada_idx]
    }
    
    print(f"  Train (India): {len(train_data['sequences'])} samples")
    print(f"  Val (India): {len(val_data['sequences'])} samples")
    print(f"  Test (Canada): {len(test_data['sequences'])} samples")
    
    return train_data, val_data, test_data

def main():
    print("="*60)
    print("CROP YIELD PREDICTION - DATA PREPROCESSING")
    print("="*60)
    
    # File paths
    india_path = "data/raw/crop_yield.csv"
    canada_path = "data/raw/enhanced_canadian_farm_production_dataset.csv"
    
    # Load data
    try:
        india_df = load_india_data(india_path)
        canada_df = load_canada_data(canada_path)
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease ensure these files exist:")
        print(f"  - {india_path}")
        print(f"  - {canada_path}")
        return
    
    # Create unified dataset
    df, le_region, le_crop, le_country = create_unified_dataset(india_df, canada_df)
    
    # Create sequences
    sequences, statics, labels, metadata = create_sequences(df, seq_len=5)
    
    # Normalize
    sequences_norm, statics_norm, scaler_dyn, scaler_stat = normalize_features(
        sequences, statics
    )
    
    # Split data
    train_data, val_data, test_data = split_by_country(
        sequences_norm, statics_norm, labels, metadata
    )
    
    # Save processed data
    print("\nSaving processed data...")
    
    np.savez('data/processed/train.npz',
             sequences=train_data['sequences'],
             statics=train_data['statics'],
             labels=train_data['labels'])
    
    np.savez('data/processed/val.npz',
             sequences=val_data['sequences'],
             statics=val_data['statics'],
             labels=val_data['labels'])
    
    np.savez('data/processed/test.npz',
             sequences=test_data['sequences'],
             statics=test_data['statics'],
             labels=test_data['labels'])
    
    # Save metadata separately
    import pickle
    with open('data/processed/metadata.pkl', 'wb') as f:
        pickle.dump({
            'train': train_data['metadata'],
            'val': val_data['metadata'],
            'test': test_data['metadata']
        }, f)
    
    print("  ✓ Saved train.npz")
    print("  ✓ Saved val.npz")
    print("  ✓ Saved test.npz")
    print("  ✓ Saved metadata.pkl")
    
    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE!")
    print("="*60)
    print("\nNext step: Run 'python src/02_train_baseline.py'")

if __name__ == "__main__":
    main()