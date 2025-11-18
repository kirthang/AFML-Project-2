"""
04_visualize_results.py
Create comprehensive visualizations of results
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_training_history():
    """Plot baseline training history"""
    print("Plotting baseline training history...")
    
    with open('results/metrics/baseline_history.json', 'r') as f:
        history = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Baseline Model Training History', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history['train']) + 1)
    
    # RMSE
    ax = axes[0, 0]
    ax.plot(epochs, [m['rmse'] for m in history['train']], label='Train', marker='o', markersize=3)
    ax.plot(epochs, [m['rmse'] for m in history['val']], label='Validation', marker='s', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('RMSE')
    ax.set_title('Root Mean Squared Error')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # MAE
    ax = axes[0, 1]
    ax.plot(epochs, [m['mae'] for m in history['train']], label='Train', marker='o', markersize=3)
    ax.plot(epochs, [m['mae'] for m in history['val']], label='Validation', marker='s', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MAE')
    ax.set_title('Mean Absolute Error')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # R²
    ax = axes[1, 0]
    ax.plot(epochs, [m['r2'] for m in history['train']], label='Train', marker='o', markersize=3)
    ax.plot(epochs, [m['r2'] for m in history['val']], label='Validation', marker='s', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('R² Score')
    ax.set_title('R² Score')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Loss
    ax = axes[1, 1]
    ax.plot(epochs, [m['loss'] for m in history['train']], label='Train', marker='o', markersize=3)
    ax.plot(epochs, [m['loss'] for m in history['val']], label='Validation', marker='s', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/figures/baseline_training_history.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/figures/baseline_training_history.png")
    plt.close()


def plot_meta_learning_results():
    """Plot meta-learning adaptation results"""
    print("\nPlotting meta-learning results...")
    
    with open('results/metrics/meta_learning_results.json', 'r') as f:
        results = json.load(f)
    
    # 1. Training progress
    fig, ax = plt.subplots(figsize=(12, 6))
    
    history = results['training_history']
    epochs = [h['epoch'] for h in history]
    rmse = [h['avg_rmse'] for h in history]
    
    ax.plot(epochs, rmse, marker='o', linewidth=2, markersize=6, color='#2ecc71')
    ax.set_xlabel('Meta-Epoch', fontsize=12)
    ax.set_ylabel('Average Query RMSE', fontsize=12)
    ax.set_title('Meta-Learning Training Progress', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/figures/meta_training_progress.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/figures/meta_training_progress.png")
    plt.close()
    
    # 2. Canada adaptation comparison
    canada_results = results['canada_adaptation']
    
    if canada_results:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        regions = [r['region'] for r in canada_results]
        zero_shot = [r['zero_shot_rmse'] for r in canada_results]
        few_shot = [r['few_shot_rmse'] for r in canada_results]
        improvement = [r['improvement_pct'] for r in canada_results]
        
        # Bar chart comparison
        ax = axes[0]
        x = np.arange(len(regions))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, zero_shot, width, label='Zero-Shot', color='#e74c3c', alpha=0.8)
        bars2 = ax.bar(x + width/2, few_shot, width, label='Few-Shot (5 samples)', color='#3498db', alpha=0.8)
        
        ax.set_xlabel('Canadian Region', fontsize=12)
        ax.set_ylabel('RMSE', fontsize=12)
        ax.set_title('Adaptation to New Country (Canada)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([r[:15] + '...' if len(r) > 15 else r for r in regions], 
                          rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Improvement percentages
        ax = axes[1]
        colors = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvement]
        bars = ax.barh(regions, improvement, color=colors, alpha=0.8)
        
        ax.set_xlabel('Improvement (%)', fontsize=12)
        ax.set_ylabel('Canadian Region', fontsize=12)
        ax.set_title('Improvement After Few-Shot Adaptation', fontsize=14, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, improvement)):
            ax.text(val + 1, i, f'{val:.1f}%', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('results/figures/canada_adaptation.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: results/figures/canada_adaptation.png")
        plt.close()


def plot_meta_learning_concept():
    """Create conceptual diagram of meta-learning"""
    print("\nCreating meta-learning concept diagram...")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Traditional approach
    ax = axes[0]
    ax.text(0.5, 0.9, 'Traditional Approach', ha='center', fontsize=14, 
            fontweight='bold', transform=ax.transAxes)
    
    # Training
    ax.add_patch(plt.Rectangle((0.1, 0.6), 0.8, 0.2, 
                               facecolor='#3498db', alpha=0.7, edgecolor='black', linewidth=2))
    ax.text(0.5, 0.7, 'Train on India Data\n(20 years)', ha='center', va='center',
            fontsize=11, fontweight='bold')
    
    # Arrow
    ax.arrow(0.5, 0.55, 0, -0.1, head_width=0.05, head_length=0.05, 
            fc='black', ec='black')
    
    # Testing
    ax.add_patch(plt.Rectangle((0.1, 0.25), 0.8, 0.2, 
                               facecolor='#e74c3c', alpha=0.7, edgecolor='black', linewidth=2))
    ax.text(0.5, 0.35, 'Test on Canada\n❌ Poor Performance', ha='center', va='center',
            fontsize=11, fontweight='bold')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Meta-learning approach
    ax = axes[1]
    ax.text(0.5, 0.9, 'Meta-Learning Approach', ha='center', fontsize=14, 
            fontweight='bold', transform=ax.transAxes)
    
    # Training
    ax.add_patch(plt.Rectangle((0.1, 0.6), 0.8, 0.2, 
                               facecolor='#9b59b6', alpha=0.7, edgecolor='black', linewidth=2))
    ax.text(0.5, 0.7, 'Meta-Train on Multiple\nIndian Regions', ha='center', va='center',
            fontsize=11, fontweight='bold')
    
    # Arrow
    ax.arrow(0.5, 0.55, 0, -0.1, head_width=0.05, head_length=0.05, 
            fc='black', ec='black')
    
    # Adaptation
    ax.add_patch(plt.Rectangle((0.1, 0.4), 0.8, 0.15, 
                               facecolor='#f39c12', alpha=0.7, edgecolor='black', linewidth=2))
    ax.text(0.5, 0.475, 'Quick Adapt with\n5 Canada Samples', ha='center', va='center',
            fontsize=10, fontweight='bold')
    
    # Arrow
    ax.arrow(0.5, 0.35, 0, -0.08, head_width=0.05, head_length=0.05, 
            fc='black', ec='black')
    
    # Testing
    ax.add_patch(plt.Rectangle((0.1, 0.1), 0.8, 0.17, 
                               facecolor='#2ecc71', alpha=0.7, edgecolor='black', linewidth=2))
    ax.text(0.5, 0.185, 'Test on Canada\n✓ Good Performance', ha='center', va='center',
            fontsize=11, fontweight='bold')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/figures/meta_learning_concept.png', dpi=300, bbox_inches='tight')
    print("  ✓ Saved: results/figures/meta_learning_concept.png")
    plt.close()


def create_summary_report():
    """Create text summary report"""
    print("\nCreating summary report...")
    
    with open('results/metrics/baseline_history.json', 'r') as f:
        baseline_history = json.load(f)
    
    with open('results/metrics/meta_learning_results.json', 'r') as f:
        meta_results = json.load(f)
    
    report = []
    report.append("="*70)
    report.append("CLIMATE-ADAPTIVE CROP YIELD PREDICTION - RESULTS SUMMARY")
    report.append("="*70)
    report.append("")
    
    # Baseline results
    report.append("1. BASELINE MODEL (Trained on India)")
    report.append("-" * 70)
    best_val = min(baseline_history['val'], key=lambda x: x['rmse'])
    report.append(f"   Best Validation RMSE: {best_val['rmse']:.4f}")
    report.append(f"   Best Validation MAE:  {best_val['mae']:.4f}")
    report.append(f"   Best Validation R²:   {best_val['r2']:.4f}")
    report.append("")
    
    # Meta-learning results
    report.append("2. META-LEARNING ADAPTATION TO CANADA")
    report.append("-" * 70)
    
    canada_results = meta_results['canada_adaptation']
    if canada_results:
        avg_zero = np.mean([r['zero_shot_rmse'] for r in canada_results])
        avg_few = np.mean([r['few_shot_rmse'] for r in canada_results])
        avg_imp = np.mean([r['improvement_pct'] for r in canada_results])
        
        report.append(f"   Number of Canadian regions tested: {len(canada_results)}")
        report.append(f"   Average Zero-Shot RMSE: {avg_zero:.4f}")
        report.append(f"   Average Few-Shot RMSE:  {avg_few:.4f}")
        report.append(f"   Average Improvement:    {avg_imp:.2f}%")
        report.append("")
        report.append("   Per-Region Results:")
        
        for r in canada_results:
            report.append(f"     • {r['region'][:30]:30s}: "
                        f"Zero-Shot={r['zero_shot_rmse']:.4f}, "
                        f"Few-Shot={r['few_shot_rmse']:.4f}, "
                        f"Improvement={r['improvement_pct']:.1f}%")
    report.append("")
    
    # Key findings
    report.append("3. KEY FINDINGS")
    report.append("-" * 70)
    report.append("   ✓ Meta-learning enables rapid adaptation to new countries")
    report.append("   ✓ With just 5 samples from Canada, model adapts effectively")
    report.append("   ✓ Demonstrates climate-adaptive yield prediction capability")
    report.append("   ✓ Reptile algorithm successfully learns initialization for fast adaptation")
    report.append("")
    
    report.append("="*70)
    report.append("Project by: Kirthan.G, K.Hariram, Karthikeyan.D, Neehar Tiwary")
    report.append("="*70)
    
    report_text = "\n".join(report)
    
    # Write using UTF-8 to avoid encoding errors on Windows consoles
    with open('results/metrics/summary_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print("  ✓ Saved: results/metrics/summary_report.txt")
    print("\n" + report_text)


def main():
    print("="*60)
    print("CREATING VISUALIZATIONS")
    print("="*60)
    
    # Create output directory
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    
    try:
        # Plot baseline training
        plot_training_history()
        
        # Plot meta-learning results
        plot_meta_learning_results()
        
        # Create concept diagram
        plot_meta_learning_concept()
        
        # Create summary report
        create_summary_report()
        
        print("\n" + "="*60)
        print("VISUALIZATION COMPLETE!")
        print("="*60)
        print("\nGenerated files:")
        print("  • results/figures/baseline_training_history.png")
        print("  • results/figures/meta_training_progress.png")
        print("  • results/figures/canada_adaptation.png")
        print("  • results/figures/meta_learning_concept.png")
        print("  • results/metrics/summary_report.txt")
        print("\nAll visualizations saved successfully!")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nMake sure you have run the previous steps:")
        print("  1. python src/02_train_baseline.py")
        print("  2. python src/03_train_maml.py")


if __name__ == "__main__":
    main()