"""
03_train_maml.py
Meta-learning with Reptile algorithm for fast adaptation to new regions
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import json
import copy
import pickle
import sys
import os
import glob

sys.path.append('src')
from models import LSTMAttentionRegressor


class TaskDataset(Dataset):
    def __init__(self, sequences, statics, labels):
        self.sequences = torch.FloatTensor(sequences)
        self.statics = torch.FloatTensor(statics)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.statics[idx], self.labels[idx]


def load_data():
    """Load preprocessed data with metadata"""
    train_data = np.load('data/processed/train.npz')
    val_data = np.load('data/processed/val.npz')
    test_data = np.load('data/processed/test.npz')
    
    with open('data/processed/metadata.pkl', 'rb') as f:
        metadata = pickle.load(f)
    
    return {
        'train': {
            'sequences': train_data['sequences'],
            'statics': train_data['statics'],
            'labels': train_data['labels'],
            'metadata': metadata['train']
        },
        'val': {
            'sequences': val_data['sequences'],
            'statics': val_data['statics'],
            'labels': val_data['labels'],
            'metadata': metadata['val']
        },
        'test': {
            'sequences': test_data['sequences'],
            'statics': test_data['statics'],
            'labels': test_data['labels'],
            'metadata': metadata['test']
        }
    }


def create_region_tasks(data):
    """Group data by region to create tasks"""
    tasks = {}
    
    for i, meta in enumerate(data['metadata']):
        region = meta['region']
        
        if region not in tasks:
            tasks[region] = {
                'sequences': [],
                'statics': [],
                'labels': []
            }
        
        tasks[region]['sequences'].append(data['sequences'][i])
        tasks[region]['statics'].append(data['statics'][i])
        tasks[region]['labels'].append(data['labels'][i])
    
    # Convert to numpy arrays
    for region in tasks:
        tasks[region]['sequences'] = np.array(tasks[region]['sequences'])
        tasks[region]['statics'] = np.array(tasks[region]['statics'])
        tasks[region]['labels'] = np.array(tasks[region]['labels'])
    
    return tasks


def split_support_query(task_data, k_support=5):
    """Split task data into support and query sets"""
    n_samples = len(task_data['sequences'])
    
    if n_samples <= k_support:
        # If not enough samples, use all for support and query
        return task_data, task_data
    
    indices = np.random.permutation(n_samples)
    support_idx = indices[:k_support]
    query_idx = indices[k_support:]
    
    support = {
        'sequences': task_data['sequences'][support_idx],
        'statics': task_data['statics'][support_idx],
        'labels': task_data['labels'][support_idx]
    }
    
    query = {
        'sequences': task_data['sequences'][query_idx],
        'statics': task_data['statics'][query_idx],
        'labels': task_data['labels'][query_idx]
    }
    
    return support, query


def inner_loop_adapt(model, support_data, inner_lr=1e-2, inner_steps=5, device='cpu'):
    """Adapt model to task using support set"""
    # Clone model for adaptation
    adapted_model = copy.deepcopy(model)
    adapted_model.train()
    
    # Create optimizer for adapted model
    optimizer = optim.SGD(adapted_model.parameters(), lr=inner_lr)
    criterion = nn.MSELoss()
    
    # Create support dataloader
    support_dataset = TaskDataset(
        support_data['sequences'],
        support_data['statics'],
        support_data['labels']
    )
    support_loader = DataLoader(support_dataset, batch_size=len(support_dataset), shuffle=True)
    
    # Inner loop adaptation with stability checks (gradient clipping and NaN guards)
    for step in range(inner_steps):
        for x_seq, x_static, y in support_loader:
            x_seq = x_seq.to(device)
            x_static = x_static.to(device)
            y = y.to(device).unsqueeze(-1)
            
            optimizer.zero_grad()
            y_pred = adapted_model(x_seq, x_static)
            loss = criterion(y_pred, y)
            # If loss is not finite, abort adaptation and return adapted_model as-is
            if not torch.isfinite(loss):
                return adapted_model
            loss.backward()
            # Clip gradients to avoid exploding gradients
            torch.nn.utils.clip_grad_norm_(adapted_model.parameters(), max_norm=5.0)
            optimizer.step()
    
    return adapted_model


def evaluate_on_query(model, query_data, device='cpu'):
    """Evaluate model on query set"""
    model.eval()
    criterion = nn.MSELoss()
    
    query_dataset = TaskDataset(
        query_data['sequences'],
        query_data['statics'],
        query_data['labels']
    )
    query_loader = DataLoader(query_dataset, batch_size=len(query_dataset), shuffle=False)
    
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x_seq, x_static, y in query_loader:
            x_seq = x_seq.to(device)
            x_static = x_static.to(device)
            y = y.to(device).unsqueeze(-1)
            
            y_pred = model(x_seq, x_static)
            loss = criterion(y_pred, y)
            
            total_loss += loss.item()
            all_preds.append(y_pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())
    
    all_preds = np.concatenate(all_preds).flatten()
    all_targets = np.concatenate(all_targets).flatten()
    
    rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))
    mae = np.mean(np.abs(all_preds - all_targets))
    
    return {'rmse': float(rmse), 'mae': float(mae), 'loss': total_loss}


def reptile_meta_update(meta_model, adapted_models, meta_lr=1e-3):
    """Update meta-model using Reptile algorithm"""
    meta_params = dict(meta_model.named_parameters())

    def model_is_finite(m):
        for p in m.parameters():
            if not torch.isfinite(p).all():
                return False
        return True

    with torch.no_grad():
        for name, meta_param in meta_params.items():
            # Average the updates from all adapted models, but skip invalid adapted models
            updates = []
            for adapted_model in adapted_models:
                if not model_is_finite(adapted_model):
                    # skip adapted models that became NaN/Inf during inner-loop
                    continue
                adapted_param = dict(adapted_model.named_parameters())[name]
                update = adapted_param.data - meta_param.data
                # skip updates that contain NaN/Inf
                if not torch.isfinite(update).all():
                    continue
                updates.append(update)

            if not updates:
                # Nothing to apply for this parameter
                continue

            # Average update
            avg_update = torch.stack(updates).mean(dim=0)
            if not torch.isfinite(avg_update).all():
                # skip if average update is invalid
                continue

            # Apply update
            meta_param.data.add_(avg_update, alpha=meta_lr)


def main():
    print("="*60)
    print("META-LEARNING WITH REPTILE")
    print("="*60)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load data
    print("\nLoading data...")
    data = load_data()
    
    print(f"  Train: {len(data['train']['sequences'])} samples")
    print(f"  Val: {len(data['val']['sequences'])} samples")
    print(f"  Test (Canada): {len(data['test']['sequences'])} samples")
    
    # Create region-based tasks
    print("\nCreating region-based tasks...")
    train_tasks = create_region_tasks(data['train'])
    print(f"  Training regions: {len(train_tasks)}")
    
    # Initialize meta-model
    print("\nInitializing meta-model...")
    dyn_dim = data['train']['sequences'].shape[2]
    static_dim = data['train']['statics'].shape[1]
    
    meta_model = LSTMAttentionRegressor(
        dynamic_input_dim=dyn_dim,
        static_input_dim=static_dim,
        lstm_hidden_dim=128,
        lstm_layers=2,
        attn_dim=64,
        fc_hidden_dim=128,
        dropout=0.3
    ).to(device)
    
    print(f"  Model parameters: {sum(p.numel() for p in meta_model.parameters()):,}")
    
    # Meta-learning hyperparameters
    meta_epochs = 20
    meta_batch_size = 4
    k_support = 5
    inner_lr = 1e-2
    inner_steps = 5
    meta_lr = 1e-3
    
    print(f"\nMeta-learning hyperparameters:")
    print(f"  Meta epochs: {meta_epochs}")
    print(f"  Meta batch size: {meta_batch_size}")
    print(f"  Support samples: {k_support}")
    print(f"  Inner learning rate: {inner_lr}")
    print(f"  Inner steps: {inner_steps}")
    print(f"  Meta learning rate: {meta_lr}")
    
    # Training
    history = []
    region_names = list(train_tasks.keys())
    
    print("\nStarting meta-training...")
    print("-"*60)
    
    for epoch in range(1, meta_epochs + 1):
        print(f"\nMeta-Epoch {epoch}/{meta_epochs}")
        
        epoch_losses = []
        
        # Sample tasks for this epoch
        n_batches = max(1, len(region_names) // meta_batch_size)
        
        for batch_idx in tqdm(range(n_batches), desc=f"Epoch {epoch}"):
            # Sample batch of tasks
            batch_regions = np.random.choice(region_names, size=min(meta_batch_size, len(region_names)), replace=False)
            
            adapted_models = []
            batch_losses = []
            
            for region in batch_regions:
                task_data = train_tasks[region]
                
                # Split into support and query
                support, query = split_support_query(task_data, k_support=k_support)
                
                # Adapt to support set
                adapted_model = inner_loop_adapt(
                    meta_model, support,
                    inner_lr=inner_lr,
                    inner_steps=inner_steps,
                    device=device
                )
                
                # Evaluate on query set
                metrics = evaluate_on_query(adapted_model, query, device=device)
                batch_losses.append(metrics['rmse'])
                
                adapted_models.append(adapted_model)
            
            # Meta-update
            if adapted_models:
                reptile_meta_update(meta_model, adapted_models, meta_lr=meta_lr)
                epoch_losses.extend(batch_losses)
        
        avg_loss = np.mean(epoch_losses) if epoch_losses else 0
        history.append({'epoch': epoch, 'avg_rmse': float(avg_loss)})
        
        print(f"  Average Query RMSE: {avg_loss:.4f}")
        
        # Save checkpoint
        if epoch % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': meta_model.state_dict(),
                'meta_lr': meta_lr,
                'history': history
            }, f'checkpoints/meta_model_epoch_{epoch}.pt')
            print(f"  ✓ Checkpoint saved")
    
    # Save final meta-model
    torch.save({
        'epoch': meta_epochs,
        'model_state_dict': meta_model.state_dict(),
        'meta_lr': meta_lr,
        'history': history
    }, 'checkpoints/meta_model_final.pt')
    
    # Sanity check: ensure meta_model parameters are finite before testing
    def has_invalid_params(m):
        for p in m.parameters():
            if not torch.isfinite(p).all():
                return True
        return False

    if has_invalid_params(meta_model):
        print('\nWARNING: Meta-model contains NaN/Inf parameters after training.')
        print('Attempting to recover from last good epoch checkpoint...')

        # Search for epoch checkpoints (newest first)
        ckpts = sorted(glob.glob('checkpoints/meta_model_epoch_*.pt'),
                       key=lambda p: int(os.path.splitext(p)[0].split('_')[-1]),
                       reverse=True)

        recovered = False
        for ck in ckpts:
            try:
                ckdata = torch.load(ck, map_location=device)
                tmp = LSTMAttentionRegressor(
                    dynamic_input_dim=dyn_dim,
                    static_input_dim=static_dim,
                    lstm_hidden_dim=128,
                    lstm_layers=2,
                    attn_dim=64,
                    fc_hidden_dim=128,
                    dropout=0.3
                ).to(device)
                tmp.load_state_dict(ckdata['model_state_dict'])
                if not has_invalid_params(tmp):
                    meta_model.load_state_dict(ckdata['model_state_dict'])
                    print(f'  ✓ Recovered meta-model from {ck}')
                    recovered = True
                    break
            except Exception as e:
                print(f'  - Failed to load {ck}: {e}')

        if not recovered:
            print('No valid checkpoint found. Reinitializing meta-model with random weights.')
            meta_model = LSTMAttentionRegressor(
                dynamic_input_dim=dyn_dim,
                static_input_dim=static_dim,
                lstm_hidden_dim=128,
                lstm_layers=2,
                attn_dim=64,
                fc_hidden_dim=128,
                dropout=0.3
            ).to(device)

    print("\n" + "="*60)
    print("TESTING ADAPTATION TO CANADA (NEW COUNTRY)")
    print("="*60)
    
    # Test on Canada data (completely new country)
    test_tasks = create_region_tasks(data['test'])
    print(f"\nCanada regions for testing: {len(test_tasks)}")
    
    results = []
    
    for region_name, task_data in test_tasks.items():
        if len(task_data['sequences']) < k_support + 2:
            continue
        
        # Split into support and query
        support, query = split_support_query(task_data, k_support=k_support)
        
        # Zero-shot performance (no adaptation)
        zero_shot_metrics = evaluate_on_query(meta_model, query, device=device)
        
        # Few-shot adaptation
        adapted_model = inner_loop_adapt(
            meta_model, support,
            inner_lr=inner_lr,
            inner_steps=inner_steps,
            device=device
        )
        
        # Few-shot performance
        few_shot_metrics = evaluate_on_query(adapted_model, query, device=device)
        
        improvement = ((zero_shot_metrics['rmse'] - few_shot_metrics['rmse']) / 
                      zero_shot_metrics['rmse'] * 100)
        
        result = {
            'region': region_name,
            'zero_shot_rmse': zero_shot_metrics['rmse'],
            'few_shot_rmse': few_shot_metrics['rmse'],
            'improvement_pct': improvement
        }
        results.append(result)
        
        print(f"\n{region_name}:")
        print(f"  Zero-shot RMSE: {zero_shot_metrics['rmse']:.4f}")
        print(f"  Few-shot RMSE:  {few_shot_metrics['rmse']:.4f}")
        print(f"  Improvement:    {improvement:.2f}%")
    
    # Save results
    with open('results/metrics/meta_learning_results.json', 'w') as f:
        json.dump({
            'training_history': history,
            'canada_adaptation': results
        }, f, indent=2)
    
    # Summary
    print("\n" + "="*60)
    print("META-LEARNING COMPLETE!")
    print("="*60)
    
    if results:
        avg_improvement = np.mean([r['improvement_pct'] for r in results])
        print(f"\nAverage improvement on Canada: {avg_improvement:.2f}%")
        print(f"Tested on {len(results)} Canadian regions")
    
    print(f"\nModel saved to: checkpoints/meta_model_final.pt")
    print(f"Results saved to: results/metrics/meta_learning_results.json")
    print("\nNext step: Run 'python src/04_visualize_results.py'")


if __name__ == "__main__":
    main()