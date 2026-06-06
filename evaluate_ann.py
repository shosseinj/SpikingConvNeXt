# evaluate_ann.py - Evaluate the trained ANN model

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.convnext import ConvNeXtANN
import os
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='./ann_checkpoints_cifar/ann_best.pth', type=str,
                        help='Path to model checkpoint')
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--save_confusion', action='store_true', help='Save confusion matrix')
    return parser.parse_args()

def evaluate_model(model, test_loader, device, criterion=None):
    """Evaluate model and return metrics"""
    model.eval()
    
    all_preds = []
    all_targets = []
    total_loss = 0.0
    correct = 0
    total = 0
    
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    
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
            
            # Update progress bar
            current_acc = 100.0 * correct / total
            pbar.set_postfix({'acc': f'{current_acc:.2f}%', 'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    
    return {
        'accuracy': accuracy,
        'loss': avg_loss,
        'predictions': np.array(all_preds),
        'targets': np.array(all_targets)
    }

def plot_confusion_matrix(targets, predictions, class_names, save_path='confusion_matrix.png'):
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
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data transforms (same as test)
    test_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load test dataset
    data_path = './dataset/'
    test_path = os.path.join(data_path, 'test')
    
    print(f"Loading test data from {test_path}")
    test_dataset = datasets.ImageFolder(root=test_path, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                             shuffle=False, num_workers=args.num_workers)
    
    print(f"Number of test samples: {len(test_dataset)}")
    print(f"Number of classes: {len(test_dataset.classes)}")
    print(f"Classes: {test_dataset.classes}")
    
    # Create model
    model = ConvNeXtANN(num_classes=10).to(device)
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        epoch = checkpoint.get('epoch', 'unknown')
        best_acc = checkpoint.get('accuracy', 'unknown')
        print(f"Checkpoint info - Epoch: {epoch}, Best Accuracy: {best_acc}%")
    else:
        state_dict = checkpoint
        epoch = 'unknown'
        best_acc = 'unknown'
    
    # Load weights
    model.load_state_dict(state_dict)
    print("Model weights loaded successfully!")
    
    # Evaluate
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    results = evaluate_model(model, test_loader, device)
    
    # Print results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Test Accuracy: {results['accuracy']:.2f}%")
    print(f"Test Loss: {results['loss']:.4f}")
    print(f"Total samples: {len(results['targets'])}")
    print(f"Correct predictions: {(results['predictions'] == results['targets']).sum()}")
    print(f"Wrong predictions: {(results['predictions'] != results['targets']).sum()}")
    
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
                              class_names, save_path='confusion_matrix_ann.png')
    
    # Save detailed results to file
    output_file = 'evaluation_results.txt'
    with open(output_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("MODEL EVALUATION RESULTS\n")
        f.write("="*60 + "\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Epoch: {epoch}\n")
        f.write(f"Best accuracy from checkpoint: {best_acc}%\n")
        f.write(f"\nTest Accuracy: {results['accuracy']:.2f}%\n")
        f.write(f"Test Loss: {results['loss']:.4f}\n")
        f.write(f"Total samples: {len(results['targets'])}\n")
        f.write(f"Correct: {(results['predictions'] == results['targets']).sum()}\n")
        f.write(f"Wrong: {(results['predictions'] != results['targets']).sum()}\n")
        f.write("\nPer-class accuracy:\n")
        for i, class_name in enumerate(class_names):
            mask = results['targets'] == i
            if mask.sum() > 0:
                class_acc = 100.0 * (results['predictions'][mask] == i).sum() / mask.sum()
                f.write(f"  {class_name}: {class_acc:.2f}%\n")
    
    print(f"\nDetailed results saved to {output_file}")

if __name__ == '__main__':
    main()