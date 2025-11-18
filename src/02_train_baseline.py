"""
02_train_baseline.py
Train baseline LSTM model on India data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import json
import sys
import os

sys.path.append('src')
from models import LSTMAttentionRegressor


class CropYieldDataset(Dataset):
    def __init__(self, sequences, statics, labels):
        self.sequences = torch.FloatTensor(sequences)
        self.statics = torch.FloatTensor(statics)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.statics[idx], self.labels[idx]


def load_data(split='train'):
    """Load preprocessed data"""
    data = np.load(f'data/processed/{split}.npz')
    return data['sequences'], data['statics'], data['labels']


def compute_metrics(y_pred, y_true):
    """Compute evaluation metrics"""
    y_pred = y_pred.detach().cpu().numpy().flatten()
    y_true = y_true.detach().cpu().numpy().flatten()
    
    mse = np.mean((y_pred - y_true) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_pred - y_true))
    
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    
    return {
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'mse': float(mse)
    }


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(loader, desc='Training')
    for x_seq, x_static, y in pbar:
        x_seq = x_seq.to(device)
        x_static = x_static.to(device)
        y = y.to(device).unsqueeze(-1)
        
        optimizer.zero_grad()
        
        y_pred = model(x_seq, x_static)
        loss = criterion(y_pred, y)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * x_seq.size(0)
        all_preds.append(y_pred)
        all_targets.append(y)
        
        pbar.set_postfix({'loss': loss.item()})
    
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    metrics = compute_metrics(all_preds, all_targets)
    metrics['loss'] = total_loss / len(loader.dataset)
    
    return metrics


def evaluate(model, loader, criterion, device):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x_seq, x_static, y in tqdm(loader, desc='Evaluating'):
            x_seq = x_seq.to(device)
            x_static = x_static.to(device)
            y = y.to(device).unsqueeze(-1)
            
            y_pred = model(x_seq, x_static)
            loss = criterion(y_pred, y)
            
            total_loss += loss.item() * x_seq.size(0)
            all_preds.append(y_pred)
            all_targets.append(y)
    
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    metrics = compute_metrics(all_preds, all_targets)
    metrics['loss'] = total_loss / len(loader.dataset)
    
    return metrics


def main():
    print("="*60)
    print("BASELINE MODEL TRAINING")
    print("="*60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load data
    print("\nLoading data...")
    X_train, S_train, y_train = load_data('train')
    X_val, S_val, y_val = load_data('val')
    
    print(f"  Train: {X_train.shape[0]} samples")
    print(f"  Val: {X_val.shape[0]} samples")
    print(f"  Sequence length: {X_train.shape[1]}")
    print(f"  Dynamic features: {X_train.shape[2]}")
    print(f"  Static features: {S_train.shape[1]}")
    
    # Create datasets
    train_dataset = CropYieldDataset(X_train, S_train, y_train)
    val_dataset = CropYieldDataset(X_val, S_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # Model
    print("\nInitializing model...")
    model = LSTMAttentionRegressor(
        dynamic_input_dim=X_train.shape[2],
        static_input_dim=S_train.shape[1],
        lstm_hidden_dim=128,
        lstm_layers=2,
        attn_dim=64,
        fc_hidden_dim=128,
        dropout=0.3
    ).to(device)
    
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    # Some torch versions do not accept `verbose` in ReduceLROnPlateau
    # so we omit it for compatibility.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Training loop
    epochs = 50
    best_val_rmse = float('inf')
    history = {'train': [], 'val': []}
    
    print(f"\nTraining for {epochs} epochs...")
    print("-"*60)
    
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_metrics['rmse'])
        
        # Save metrics
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        
        # Print metrics
        print(f"\n  Train - RMSE: {train_metrics['rmse']:.4f}, "
              f"MAE: {train_metrics['mae']:.4f}, R²: {train_metrics['r2']:.4f}")
        print(f"  Val   - RMSE: {val_metrics['rmse']:.4f}, "
              f"MAE: {val_metrics['mae']:.4f}, R²: {val_metrics['r2']:.4f}")
        
        # Save best model
        if val_metrics['rmse'] < best_val_rmse:
            best_val_rmse = val_metrics['rmse']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_rmse': best_val_rmse,
                'metrics': val_metrics
            }, 'checkpoints/baseline_best.pt')
            print(f"  ✓ Saved best model (RMSE: {best_val_rmse:.4f})")
    
    # Save final model
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': val_metrics
    }, 'checkpoints/baseline_final.pt')
    
    # Save training history
    with open('results/metrics/baseline_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "="*60)
    print("BASELINE TRAINING COMPLETE!")
    print("="*60)
    print(f"\nBest Validation RMSE: {best_val_rmse:.4f}")
    print(f"Model saved to: checkpoints/baseline_best.pt")
    print(f"Training history saved to: results/metrics/baseline_history.json")
    print("\nNext step: Run 'python src/03_train_maml.py'")


if __name__ == "__main__":
    main()