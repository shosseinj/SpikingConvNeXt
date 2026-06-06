# 32_evaluate_snn_fixed.py

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

from models.convnext import ConvNeXtSpiking


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='./hossein_output32_32/checkpoint-best.pth', type=str,
                        help='Path to SNN model checkpoint')
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--save_confusion', action='store_true', help='Save confusion matrix')
    parser.add_argument('--ttfs_tmin', default=0.0, type=float)
    parser.add_argument('--ttfs_tmax', default=1.0, type=float)
    return parser.parse_args()


def load_checkpoint(model, checkpoint_path, device):
    """Load checkpoint with correct key mapping"""
    print(f"\nLoading checkpoint from: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    print(f"Checkpoint keys: {list(checkpoint.keys())}")
    
    # Get state dict
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
        print("Using checkpoint['model']")
    else:
        state_dict = checkpoint
        print("Using checkpoint directly")
    
    # The checkpoint already has the correct format for ConvNeXtSpiking!
    # The keys match: downsample_layers.0.conv.weight (correct for SpikingDownsample)
    
    # Check what the current model expects
    print("\nChecking model structure...")
    current_keys = model.state_dict().keys()
    print(f"Model expects {len(list(current_keys))} keys")
    
    # Load with strict=False to see what's missing
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    
    print(f"\nMissing keys: {len(missing)}")
    if missing:
        print(f"  First 10 missing: {list(missing)[:10]}")
    print(f"Unexpected keys: {len(unexpected)}")
    if unexpected:
        print(f"  First 10 unexpected: {list(unexpected)[:10]}")
    
    # Get epoch info
    epoch = checkpoint.get('epoch', 'unknown')
    
    print(f"\nCheckpoint info:")
    print(f"  Epoch: {epoch}")
    
    return model


def evaluate_model(model, test_loader, device):
    """Evaluate model and return metrics"""
    model.eval()
    
    all_preds = []
    all_targets = []
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    
    print("\nRunning evaluation...")
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Evaluating')
        for images, targets in pbar:
            images, targets = images.to(device), targets.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, targets)
            
            preds = outputs.argmax(1)
            
            total_loss += loss.item() * images.size(0)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            current_acc = 100.0 * correct / total
            pbar.set_postfix({'acc': f'{current_acc:.2f}%', 'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'predictions': np.array(all_preds),
        'targets': np.array(all_targets),
    }


def plot_confusion_matrix(targets, predictions, class_names, save_path='confusion_matrix_snn.png'):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(targets, predictions)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=class_names, yticklabels=class_names)
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('True')
    ax1.set_title('Confusion Matrix (Counts)')
    
    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', ax=ax2,
                xticklabels=class_names, yticklabels=class_names)
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('True')
    ax2.set_title('Confusion Matrix (Normalized)')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Confusion matrix saved to {save_path}")


def main():
    args = get_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data transforms
    test_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load test dataset
    test_path = './dataset/test'
    print(f"Loading test data from {test_path}")
    test_dataset = datasets.ImageFolder(root=test_path, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                             shuffle=False, num_workers=args.num_workers)
    
    print(f"Number of test samples: {len(test_dataset)}")
    print(f"Number of classes: {len(test_dataset.classes)}")
    print(f"Classes: {test_dataset.classes}")
    
    # Create SNN model - MUST MATCH TRAINING ARCHITECTURE
    # Your training used depths=(2,2,4,2) and dims=(48,96,192,384)
    # But the checkpoint shows dims=(96,192,384,768) based on the weights shape
    # Let's create model that matches the checkpoint
    
    from models.convnext import ConvNeXtSpiking
    
    # Based on checkpoint weights:
    # downsample_layers.0.conv.weight: [96, 3, 3, 3] -> dims[0]=96
    # downsample_layers.1.conv.weight: [192, 96, 2, 2] -> dims[1]=192
    # downsample_layers.2.conv.weight: [384, 192, 2, 2] -> dims[2]=384
    # downsample_layers.3.conv.weight: [768, 384, 2, 2] -> dims[3]=768
    
    model = ConvNeXtSpiking(
        num_classes=10,
        depths=(3, 3, 9, 3),  # ImageNet depths (based on number of blocks in checkpoint)
        dims=(96, 192, 384, 768),  # ImageNet dims
        t_min=args.ttfs_tmin,
        t_max=args.ttfs_tmax
    ).to(device)
    
    print(f"\nModel created with dims=(96,192,384,768), depths=(3,3,9,3)")
    
    # Load checkpoint
    model = load_checkpoint(model, args.checkpoint, device)
    
    # Evaluate
    print("\n" + "="*60)
    print("EVALUATING SNN MODEL")
    print("="*60)
    
    results = evaluate_model(model, test_loader, device)
    
    # Print results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Test Accuracy: {results['accuracy']:.2f}%")
    print(f"Test Loss: {results['loss']:.4f}")
    print(f"Correct: {(results['predictions'] == results['targets']).sum()}")
    print(f"Wrong: {(results['predictions'] != results['targets']).sum()}")
    
    # Per-class accuracy
    print("\n" + "="*60)
    print("PER-CLASS ACCURACY")
    print("="*60)
    
    class_names = test_dataset.classes
    for i, class_name in enumerate(class_names):
        mask = results['targets'] == i
        if mask.sum() > 0:
            class_acc = 100.0 * (results['predictions'][mask] == i).sum() / mask.sum()
            print(f"{class_name:15s}: {class_acc:.2f}%")
    
    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(results['targets'], results['predictions'], 
                                target_names=class_names, digits=4))
    
    # Save confusion matrix
    if args.save_confusion:
        plot_confusion_matrix(results['targets'], results['predictions'], 
                              class_names, save_path='confusion_matrix_snn.png')
    
    # Save results
    with open('snn_evaluation_results.txt', 'w') as f:
        f.write("="*60 + "\n")
        f.write("SNN MODEL EVALUATION RESULTS\n")
        f.write("="*60 + "\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Test Accuracy: {results['accuracy']:.2f}%\n")
        f.write(f"Test Loss: {results['loss']:.4f}\n")
        f.write(f"Correct: {(results['predictions'] == results['targets']).sum()}\n")
        f.write(f"Wrong: {(results['predictions'] != results['targets']).sum()}\n")
        f.write("\nPer-class accuracy:\n")
        for i, class_name in enumerate(class_names):
            mask = results['targets'] == i
            if mask.sum() > 0:
                class_acc = 100.0 * (results['predictions'][mask] == i).sum() / mask.sum()
                f.write(f"  {class_name}: {class_acc:.2f}%\n")
    
    print(f"\nResults saved to snn_evaluation_results.txt")


if __name__ == '__main__':
    main()