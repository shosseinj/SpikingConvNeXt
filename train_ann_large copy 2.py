import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import argparse
from tqdm import tqdm
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy

# -------------------------------------------------------------------
# ConvNeXt Block with BatchNorm + ReLU (same architecture, ReLU instead of GELU)
# -------------------------------------------------------------------
class SpikeAct(nn.Module):
    def __init__(self, threshold=1.0):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        # Single time step: binary spike if input >= threshold
        return (x >= self.threshold).float()
    
class BlockBN(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = SpikeAct() #nn.ReLU()                # Changed from GELU to ReLU
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.bn2 = nn.BatchNorm2d(dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) if layer_scale_init_value > 0 else None
        self.drop_path = nn.Identity()

    def forward(self, x):
        inp = x
        x = self.dwconv(x)
        x = self.bn1(x)
        x = x.permute(0, 2, 3, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        x = self.bn2(x)
        if self.gamma is not None:
            x = self.gamma.view(1, -1, 1, 1) * x
        return inp + self.drop_path(x)


class ConvNeXtANN_Large(nn.Module):
    def __init__(self, in_chans=3, num_classes=10,
                 depths=(3, 3, 9, 3),        # Tiny
                 dims=(96, 192, 384, 768),
                 drop_path_rate=0.1,
                 layer_scale_init_value=1e-6):
        super().__init__()

        # Stem with BatchNorm + ReLU
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            # nn.ReLU()                         # ReLU here as well
        )

        # Downsample layers
        self.downsample_layers = nn.ModuleList()
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2, bias=False),
                    nn.BatchNorm2d(dims[i+1]),
                    # nn.ReLU()
                )
            )

        # Stages
        dp_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cur = 0
        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.Sequential(*[
                BlockBN(dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value)
                for j in range(depths[i])
            ])
            self.stages.append(stage)
            cur += depths[i]

        # Head
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = 1-x
        x = self.stem(x)
        for i in range(4):
            if i > 0:
                x = self.downsample_layers[i-1](x)
            x = self.stages[i](x)
        x = x.mean([-2, -1])
        return self.head(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--epochs', default=300, type=int)
    parser.add_argument('--lr', default=3e-4, type=float)          # Lower LR for fine‑tuning
    parser.add_argument('--min_lr', default=1e-6, type=float)
    parser.add_argument('--weight_decay', default=5e-5, type=float)
    parser.add_argument('--data_path', default='./dataset', type=str)
    parser.add_argument('--output_dir', default='./Weights/ann_relu_results', type=str)
    parser.add_argument('--gelu_ckpt', default='./Weights/snn_relu_results/snn_epoch_6_acc36.60.pth', type=str,  # Path to GELU checkpoint
                        help='Pretrained GELU model weights')
    parser.add_argument('--warmup_epochs', default=5, type=int)   # Shorter warmup for fine‑tuning
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.output_dir, exist_ok=True)

    # -------------------------------------------------------------------
    # Data: NO Normalization (to match SNN input range [0,1])
    # -------------------------------------------------------------------
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),                        # Only ToTensor, no Normalize
        transforms.RandomErasing(p=0.25),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),                        # Same here
    ])

    train_set = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform_train)
    test_set = datasets.ImageFolder(os.path.join(args.data_path, 'test'), transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    # Mixup (same as before)
    mixup_fn = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0,
                     label_smoothing=0.1, num_classes=10)
    criterion = SoftTargetCrossEntropy()

    # -------------------------------------------------------------------
    # Create ReLU model and load GELU pretrained weights
    # -------------------------------------------------------------------
    model = ConvNeXtANN_Large(num_classes=10)
    model.to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Load the GELU checkpoint (architecture identical except activation, so strict=True works)
    if os.path.exists(args.gelu_ckpt):
        print(f"Loading GELU pretrained weights from {args.gelu_ckpt}")
        ckpt = torch.load(args.gelu_ckpt, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        print("Weights loaded successfully.")
    else:
        print(f"Warning: GELU checkpoint not found at {args.gelu_ckpt}, training from scratch.")

    # -------------------------------------------------------------------
    # Optimizer & scheduler (fine‑tuning settings)
    # -------------------------------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')

        for imgs, targets in pbar:
            imgs, targets = imgs.to(device), targets.to(device)
            imgs, targets = mixup_fn(imgs, targets)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            pred = outputs.argmax(1)
            hard_targets = targets.argmax(1) if len(targets.shape) > 1 else targets
            correct += (pred == hard_targets).sum().item()
            total += imgs.size(0)
            pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})

        scheduler.step()

        # Evaluate
        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for imgs, targets in test_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                outputs = model(imgs)
                test_correct += (outputs.argmax(1) == targets).sum().item()
                test_total += targets.size(0)
        test_acc = 100.0 * test_correct / test_total

        print(f'Epoch {epoch+1}: Train Loss={train_loss/total:.4f}, Train Acc={100.*correct/total:.2f}%, Test Acc={test_acc:.2f}%')

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'accuracy': test_acc,
            }, os.path.join(args.output_dir, 'ann_best.pth'))
            print(f'  ✓ Saved best model (acc: {test_acc:.2f}%)')

    print(f'Training complete. Best accuracy: {best_acc:.2f}%')


if __name__ == '__main__':
    main()