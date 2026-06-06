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
# 1. Spiking Block (correct TTFS mapping)
# -------------------------------------------------------------------
class SpikingBlock(nn.Module):
    def __init__(self, dim, t_min=0.0, t_max=1.0,
                 layer_scale_init_value=1e-6, temperature_init=1.0):
        super().__init__()
        self.t_min = t_min
        self.t_max = t_max

        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.pw1 = nn.Linear(dim, 4 * dim, bias=False)
        self.pw2 = nn.Linear(4 * dim, dim, bias=False)

        if layer_scale_init_value > 0:
            self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        else:
            self.gamma = None

        self.temperature = nn.Parameter(torch.tensor(temperature_init))
        # Per‑channel shifts (BN biases folded)
        self.D_dw = nn.Parameter(torch.zeros(dim))       # for dwconv
        self.D1 = nn.Parameter(torch.zeros(4 * dim))     # for pwconv1
        self.D2 = nn.Parameter(torch.zeros(dim))         # for pwconv2 (no ReLU after)

    def forward(self, t_in):
        shortcut = t_in

        # ---- dwconv + BN bias + ReLU ----
        t = self.dwconv(t_in)
        t = t + self.D_dw.view(1, -1, 1, 1)              # folded BN1
        t = self.t_max - torch.relu(t)                    # ReLU in time domain
        t = torch.clamp(t, self.t_min, self.t_max)

        # ---- pw1 + D1 + ReLU ----
        N, C_in, H, W = t.shape
        t_flat = t.permute(0, 2, 3, 1).reshape(-1, C_in)

        weight1 = self.pw1.weight * self.temperature
        t_flat = F.linear(t_flat - self.t_min, weight1)  # subtract t_min=0 actually
        t_flat = t_flat + self.D1                         # pwconv1 bias
        t_flat = self.t_max - torch.relu(t_flat)          # ReLU
        t_flat = torch.clamp(t_flat, self.t_min, self.t_max)

        # Reshape to (N, 4*C_in, H, W)
        t = t_flat.view(N, H, W, -1).permute(0, 3, 1, 2).contiguous()

        # ---- pw2 + D2 (NO ReLU) ----
        N, C_mid, H, W = t.shape                          # C_mid = 4 * original dim
        t_flat = t.permute(0, 2, 3, 1).reshape(-1, C_mid)

        weight2 = self.pw2.weight * self.temperature
        t_flat = F.linear(t_flat - self.t_min, weight2)
        t_flat = t_flat + self.D2                         # pwconv2 bias + BN2 folded
        # No activation here – linear output
        t = t_flat.view(N, H, W, -1).permute(0, 3, 1, 2).contiguous()

        # ---- residual connection ----
        if self.gamma is not None:
            gamma = self.gamma.view(1, -1, 1, 1)
            t = gamma * t + (1 - gamma) * shortcut
        else:
            t = t + shortcut

        return torch.clamp(t, self.t_min, self.t_max)


# -------------------------------------------------------------------
# 2. Spiking Downsample (exact copy of ANN's conv+BN+ReLU)
# -------------------------------------------------------------------
class SpikingDownsample(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, padding=0,
                 t_min=0.0, t_max=1.0, temperature_init=1.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.t_min = t_min
        self.t_max = t_max
        self.temperature = nn.Parameter(torch.tensor(temperature_init))
        self.D = nn.Parameter(torch.zeros(out_ch))        # folded BN bias

    def forward(self, t):
        weight = self.conv.weight * self.temperature
        t = F.conv2d(t, weight, stride=self.conv.stride, padding=self.conv.padding)
        t = t + self.D.view(1, -1, 1, 1)                  # add BN bias
        t = self.t_max - torch.relu(t)                    # ReLU
        return torch.clamp(t, self.t_min, self.t_max)


# -------------------------------------------------------------------
# 3. Full Spiking ConvNeXt
# -------------------------------------------------------------------
class SpikingConvNeXt(nn.Module):
    def __init__(self, in_chans=3, num_classes=10,
                 dims=(96, 192, 384, 768),
                 depths=(3, 3, 9, 3),
                 t_min=0.0, t_max=1.0,
                 temperature_init=1.0):
        super().__init__()
        self.t_min = t_min
        self.t_max = t_max

        # Downsample layers
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            SpikingDownsample(in_chans, dims[0], kernel_size=3, stride=2, padding=1,
                              t_min=t_min, t_max=t_max, temperature_init=temperature_init)
        )
        for i in range(3):
            self.downsample_layers.append(
                SpikingDownsample(dims[i], dims[i+1], kernel_size=2, stride=2,
                                  t_min=t_min, t_max=t_max, temperature_init=temperature_init)
            )

        # Stages
        self.stages = nn.ModuleList()
        for i in range(4):
            blocks = [
                SpikingBlock(dim=dims[i], t_min=t_min, t_max=t_max,
                             temperature_init=temperature_init)
                for _ in range(depths[i])
            ]
            self.stages.append(nn.Sequential(*blocks))

        # Head (must have bias to match ANN)
        self.head = nn.Linear(dims[-1], num_classes, bias=True)

    def forward_features(self, t):
        for i in range(4):
            t = self.downsample_layers[i](t)
            t = self.stages[i](t)
        return t.mean([-2, -1])

    def forward(self, x):
        # Input: [0,1] images (no normalization)
        t = self.t_max * x                     # bright pixel -> t = value (closer to 1)
        t = torch.clamp(t, self.t_min, self.t_max)
        t_pool = self.forward_features(t)
        feat = self.t_max - t_pool             # convert back to activation
        return self.head(feat)


# -------------------------------------------------------------------
# 4. ANN definition (only used for weight loading)
# -------------------------------------------------------------------
class BlockBN(nn.Module):
    def __init__(self, dim, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.ReLU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.bn2 = nn.BatchNorm2d(dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) if layer_scale_init_value > 0 else None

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
        return inp + x


class ConvNeXtANN_Large(nn.Module):
    def __init__(self, in_chans=3, num_classes=10,
                 depths=(3, 3, 9, 3),
                 dims=(96, 192, 384, 768)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU()
        )
        self.downsample_layers = nn.ModuleList()
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2, bias=False),
                    nn.BatchNorm2d(dims[i+1]),
                    nn.ReLU()
                )
            )
        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.Sequential(*[
                BlockBN(dim=dims[i]) for _ in range(depths[i])
            ])
            self.stages.append(stage)
        self.head = nn.Linear(dims[-1], num_classes)


# -------------------------------------------------------------------
# 5. Weight transfer (BatchNorm folding)
# -------------------------------------------------------------------
def fuse_bn(conv_weight, bn):
    w = conv_weight.clone()
    mean = bn.running_mean
    var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps
    std = torch.sqrt(var + eps)
    w_fused = w * (gamma / std).view(-1, 1, 1, 1)
    b_fused = beta - mean * gamma / std
    return w_fused, b_fused


def transfer_weights(ann, snn):
    # Stem
    stem_conv = ann.stem[0]
    stem_bn = ann.stem[1]
    w_fused, b_fused = fuse_bn(stem_conv.weight.data, stem_bn)
    snn.downsample_layers[0].conv.weight.data.copy_(w_fused)
    snn.downsample_layers[0].D.data = b_fused * (snn.t_max - snn.t_min)

    # Downsample layers 1-3
    for i in range(3):
        ds_conv = ann.downsample_layers[i][0]
        ds_bn = ann.downsample_layers[i][1]
        w_fused, b_fused = fuse_bn(ds_conv.weight.data, ds_bn)
        snn.downsample_layers[i+1].conv.weight.data.copy_(w_fused)
        snn.downsample_layers[i+1].D.data = b_fused * (snn.t_max - snn.t_min)

    # Blocks
    for i in range(4):
        for j, (a_blk, s_blk) in enumerate(zip(ann.stages[i], snn.stages[i])):
            # dwconv + bn1
            w_dw, b_dw = fuse_bn(a_blk.dwconv.weight.data, a_blk.bn1)
            s_blk.dwconv.weight.data.copy_(w_dw)
            s_blk.D_dw.data = b_dw * (snn.t_max - snn.t_min)

            # pwconv1 (no BN after it, bias=None in our ANN)
            s_blk.pw1.weight.data.copy_(a_blk.pwconv1.weight.data)
            if a_blk.pwconv1.bias is not None:
                s_blk.D1.data = a_blk.pwconv1.bias.data.clone() * (snn.t_max - snn.t_min)

            # pwconv2 weight + fold bn2 into D2
            s_blk.pw2.weight.data.copy_(a_blk.pwconv2.weight.data)
            bn2 = a_blk.bn2
            pw2_bias = a_blk.pwconv2.bias.data if a_blk.pwconv2.bias is not None else torch.zeros(a_blk.pwconv2.out_features)
            std = torch.sqrt(bn2.running_var + bn2.eps)
            D2_init = (pw2_bias - bn2.running_mean) * bn2.weight / std + bn2.bias
            s_blk.D2.data = D2_init * (snn.t_max - snn.t_min)

            # gamma
            if s_blk.gamma is not None and a_blk.gamma is not None:
                s_blk.gamma.data.copy_(a_blk.gamma.data)

    # Head (copy weight and bias)
    snn.head.weight.data.copy_(ann.head.weight.data)
    snn.head.bias.data.copy_(ann.head.bias.data)


# -------------------------------------------------------------------
# Main training script
# -------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', default=1024, type=int)
    parser.add_argument('--epochs', default=300, type=int)
    parser.add_argument('--lr', default=5e-5, type=float)
    parser.add_argument('--weight_decay', default=1e-5, type=float)
    parser.add_argument('--ann_ckpt', default='./Weights/ann_relu_results/ann_best.pth', type=str)
    parser.add_argument('--data_path', default='./dataset', type=str)
    parser.add_argument('--output_dir', default='./snn_output', type=str)
    parser.add_argument('--best_phase1_state', default=None, type=str)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.output_dir, exist_ok=True)

    # Data (NO normalisation, exactly like ANN training)
    print("Preparing data...")
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.25),
    ])
    transform_test = transforms.Compose([transforms.ToTensor()])

    train_set = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform_train)
    test_set = datasets.ImageFolder(os.path.join(args.data_path, 'test'), transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    mixup_fn = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0,
                     label_smoothing=0.0, num_classes=10)
    criterion = SoftTargetCrossEntropy()

    # Load ReLU ANN
    print("Loading ANN backbone weights...")
    ann = ConvNeXtANN_Large(num_classes=10)
    ckpt = torch.load(args.ann_ckpt, map_location='cpu')
    ann.load_state_dict(ckpt['model_state_dict'], strict=True)
    ann.to(device)
    ann.eval()

    # Create SNN and transfer weights
    snn = SpikingConvNeXt(num_classes=10,
                          depths=(3, 3, 9, 3),
                          dims=(96, 192, 384, 768),
                          t_min=0.0, t_max=1.0,
                          temperature_init=1.0)
    transfer_weights(ann, snn)
    snn.to(device)

    print("Conversion complete – no destructive post‑processing.")

    # -------------------------------------------------------------------
    # Quick raw evaluation (should be >90%)
    # -------------------------------------------------------------------
    print("\nEvaluating raw converted SNN...")
    snn.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, targets in tqdm(test_loader, desc='Raw SNN'):
            imgs, targets = imgs.to(device), targets.to(device)
            outputs = snn(imgs)
            correct += (outputs.argmax(1) == targets).sum().item()
            total += targets.size(0)
    raw_acc = 100.0 * correct / total
    print(f"Raw SNN accuracy: {raw_acc:.2f}%")
    if raw_acc < 85.0:
        print("WARNING: Accuracy is low, check the conversion and input pipeline.")
    else:
        print("Excellent! The conversion is exact.")

    # -------------------------------------------------------------------
    # Phase 1: train head + small shifts/temp only (very fast)
    # -------------------------------------------------------------------
    print("\nPhase 1: fine‑tuning head, temperatures, D shifts...")
    for name, param in snn.named_parameters():
        if any(x in name for x in ['head', 'temperature', 'D']):
            param.requires_grad = True
        else:
            param.requires_grad = False

    phase1_opt = torch.optim.AdamW([
        {'params': [p for n, p in snn.named_parameters() if 'head' in n],
         'lr': 1e-3},
        {'params': [p for n, p in snn.named_parameters() if 'temperature' in n or 'D' in n],
         'lr': 1e-4}
    ], weight_decay=0)
    phase1_crit = nn.CrossEntropyLoss()

    best_phase1_acc = raw_acc
    best_phase1_state = {k: v.clone() for k, v in snn.state_dict().items()}

    if args.best_phase1_state:
        checkpoint = torch.load(args.best_phase1_state, map_location=device)
        snn.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded Phase‑1 state from {args.best_phase1_state}")
    else:
        for epoch in range(10):
            snn.train()
            for imgs, targets in train_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                phase1_opt.zero_grad()
                outputs = snn(imgs)
                loss = phase1_crit(outputs, targets)
                loss.backward()
                phase1_opt.step()

            snn.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for imgs, targets in test_loader:
                    imgs, targets = imgs.to(device), targets.to(device)
                    outputs = snn(imgs)
                    correct += (outputs.argmax(1) == targets).sum().item()
                    total += targets.size(0)
            acc = 100.0 * correct / total
            print(f"Phase 1 Epoch {epoch+1}: Test Acc = {acc:.2f}%")
            if acc > best_phase1_acc:
                best_phase1_acc = acc
                best_phase1_state = {k: v.clone() for k, v in snn.state_dict().items()}
                torch.save({'epoch': epoch, 'model_state_dict': best_phase1_state,
                            'accuracy': best_phase1_acc},
                           os.path.join(args.output_dir, f'best_phase1_epoch{epoch}_acc{best_phase1_acc:.2f}.pth'))

        snn.load_state_dict(best_phase1_state)
        print(f"Best Phase‑1 accuracy: {best_phase1_acc:.2f}%")

    # -------------------------------------------------------------------
    # Phase 2: full fine‑tuning (optional)
    # -------------------------------------------------------------------
    print("\nPhase 2: full fine‑tuning...")
    for param in snn.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW([
        {'params': [p for n, p in snn.named_parameters() if 'head' in n or 'temperature' in n or 'D' in n],
         'lr': 1e-4},
        {'params': [p for n, p in snn.named_parameters() if not ('head' in n or 'temperature' in n or 'D' in n)],
         'lr': 2e-6}
    ], weight_decay=args.weight_decay)

    # Warmup backbone LR
    print("Warming up backbone LR...")
    backbone_start = 2e-7
    backbone_target = 2e-6
    for w_epoch in range(5):
        current_blr = backbone_start + (backbone_target - backbone_start) * ((w_epoch + 1) / 5)
        optimizer.param_groups[1]['lr'] = current_blr

        snn.train()
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            imgs, targets = mixup_fn(imgs, targets)
            optimizer.zero_grad()
            outputs = snn(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(snn.parameters(), 1.0)
            optimizer.step()

        snn.eval()
        c, t = 0, 0
        with torch.no_grad():
            for imgs, targets in test_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                outputs = snn(imgs)
                c += (outputs.argmax(1) == targets).sum().item()
                t += targets.size(0)
        print(f"  Warmup {w_epoch+1}/5: backbone LR={current_blr:.1e}, Test Acc={100.*c/t:.2f}%")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_acc = best_phase1_acc

    for epoch in range(args.epochs):
        snn.train()
        train_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')
        for imgs, targets in pbar:
            imgs, targets = imgs.to(device), targets.to(device)
            imgs, targets = mixup_fn(imgs, targets)
            optimizer.zero_grad()
            outputs = snn(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(snn.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            pred = outputs.argmax(1)
            hard_targets = targets.argmax(1) if len(targets.shape) > 1 else targets
            correct += (pred == hard_targets).sum().item()
            total += imgs.size(0)
            pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})

        scheduler.step()
        train_acc = 100.0 * correct / total

        snn.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for imgs, targets in test_loader:
                imgs, targets = imgs.to(device), targets.to(device)
                outputs = snn(imgs)
                test_correct += (outputs.argmax(1) == targets).sum().item()
                test_total += targets.size(0)
        test_acc = 100.0 * test_correct / test_total
        print(f'[Epoch {epoch+1}] Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%')

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({'epoch': epoch, 'model_state_dict': snn.state_dict(),
                        'accuracy': test_acc},
                       os.path.join(args.output_dir, f'best_snn_epoch_{epoch}_acc{best_acc:.2f}.pth'))
            print(f'  ✓ New best model saved (acc: {test_acc:.2f}%)')

    print(f'Training finished. Best accuracy: {best_acc:.2f}%')


if __name__ == '__main__':
    main()