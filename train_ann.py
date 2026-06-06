# train_ann.py – uses ConvNeXtANNMatched (perfect TTFS match)

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy, LabelSmoothingCrossEntropy
# ---- CHANGE: import the matched ANN ---------------------------------
from models.convnext import ConvNeXtANN
import os
from tqdm import tqdm

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', default=256, type=int)
    parser.add_argument('--epochs', default=300, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--weight_decay', default=5e-5, type=float)
    parser.add_argument('--mixup', default=0.8, type=float)
    parser.add_argument('--cutmix', default=1.0, type=float)
    parser.add_argument('--smoothing', default=0.1, type=float)
    parser.add_argument('--output_dir', default='./ann_checkpoints_matched/', type=str)
    parser.add_argument('--print_freq', default=50, type=int)

    # Architecture parameters (MUST MATCH YOUR SNN)
    parser.add_argument('--dims', nargs='+', type=int, default=[64, 128, 256, 512],
                        help='Feature dimensions for each stage')
    parser.add_argument('--depths', nargs='+', type=int, default=[2, 2, 4, 2],
                        help='Number of blocks at each stage')
    parser.add_argument('--drop_path_rate', type=float, default=0.1,
                        help='Stochastic depth rate')

    return parser.parse_args()

def main():
    args = get_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Data augmentation (identical to what you used for the SNN – simpler but effective)
    train_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load datasets
    data_path = './dataset/'
    train_path = os.path.join(data_path, 'train')
    test_path = os.path.join(data_path, 'test')

    print(f"Loading training data from {train_path}")
    print(f"Loading test data from {test_path}")

    train_dataset = datasets.ImageFolder(root=train_path, transform=train_transform)
    test_dataset = datasets.ImageFolder(root=test_path, transform=test_transform)

    print(f"Number of training samples: {len(train_dataset)}")
    print(f"Number of test samples: {len(test_dataset)}")
    print(f"Number of classes: {len(train_dataset.classes)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # ---- CREATE THE MATCHED ANN ------------------------------------
    print(f"\nCreating ConvNeXtANNMatched with dims={args.dims}, depths={args.depths}")
    model = ConvNeXtANN(
        num_classes=10,
        depths=tuple(args.depths),
        dims=tuple(args.dims),
        drop_path_rate=args.drop_path_rate
    ).cuda()

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Mixup / CutMix
    mixup_fn = None
    if args.mixup > 0 or args.cutmix > 0:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            prob=1.0,
            label_smoothing=args.smoothing,
            num_classes=10
        )
        criterion = SoftTargetCrossEntropy()
        print("Using Mixup + SoftTargetCrossEntropy")
    elif args.smoothing > 0:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
        print("Using LabelSmoothingCrossEntropy")
    else:
        criterion = nn.CrossEntropyLoss()
        print("Using standard CrossEntropyLoss")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0
    print(f"\nStarting training for {args.epochs} epochs...")
    print("=" * 60)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')
        for batch_idx, (images, targets) in enumerate(pbar):
            images, targets = images.cuda(), targets.cuda()

            if mixup_fn is not None:
                images, targets = mixup_fn(images, targets)
                outputs = model(images)
                loss = criterion(outputs, targets)

                with torch.no_grad():
                    pred = outputs.argmax(1)
                    if len(targets.shape) > 1:
                        orig_targets = targets.argmax(1)
                    else:
                        orig_targets = targets
                    batch_correct = (pred == orig_targets).sum().item()
                    correct += batch_correct
                    total += images.size(0)
                    batch_acc = 100.0 * batch_correct / images.size(0)
            else:
                outputs = model(images)
                loss = criterion(outputs, targets)
                pred = outputs.argmax(1)
                batch_correct = (pred == targets).sum().item()
                correct += batch_correct
                total += images.size(0)
                batch_acc = 100.0 * batch_correct / images.size(0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{batch_acc:.2f}%'
            })

        scheduler.step()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100.0 * correct / total if total > 0 else 0
        current_lr = optimizer.param_groups[0]['lr']

        print(f"\nEpoch {epoch+1}: Loss = {epoch_loss:.4f}, Train Acc = {epoch_acc:.2f}%, LR = {current_lr:.6f}")

        # Evaluate every 5 epochs (and first epoch)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, targets in tqdm(test_loader, desc='Evaluating'):
                    images, targets = images.cuda(), targets.cuda()
                    outputs = model(images)
                    pred = outputs.argmax(1)
                    correct += (pred == targets).sum().item()
                    total += targets.size(0)

            test_acc = 100.0 * correct / total
            print(f"  >>> Test Accuracy: {test_acc:.2f}% <<<")

            if test_acc > best_acc:
                best_acc = test_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'accuracy': test_acc,
                    'dims': args.dims,
                    'depths': args.depths,
                }, os.path.join(args.output_dir, 'ann_best.pth'))
                print(f"  *** New best model saved! (Accuracy: {test_acc:.2f}%) ***")

        print("-" * 60)

    print(f"\n{'='*60}")
    print(f"Training completed! Best accuracy: {best_acc:.2f}%")
    print(f"Best model saved to: {os.path.join(args.output_dir, 'ann_best.pth')}")

if __name__ == '__main__':
    main()