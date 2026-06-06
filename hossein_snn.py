import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import os

# ------------------------------------------------------------
# 1. TTFS mapping (ReLU equivalent)
# ------------------------------------------------------------
def ttfs_identity_map(x, weight, t_min, t_max):
    delta = x - t_min
    linear = F.linear(delta, weight)
    t_out = t_max - torch.relu(linear)
    t_out = torch.clamp(t_out, min=t_min, max=t_max)
    return t_out

# ------------------------------------------------------------
# 2. Spiking Block
# ------------------------------------------------------------
class SpikingBlock(nn.Module):
    def __init__(self, dim, t_min=0.0, t_max=1.0, layer_scale_init_value=1e-6,
                 temperature_init=1.0):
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

    def forward(self, t_in):
        shortcut = t_in
        t = self.dwconv(t_in)
        N, C, H, W = t.shape
        t = t.permute(0, 2, 3, 1).reshape(-1, C)

        t = ttfs_identity_map(t, self.pw1.weight * self.temperature, self.t_min, self.t_max)
        t = ttfs_identity_map(t, self.pw2.weight * self.temperature, self.t_min, self.t_max)

        t = t.view(N, H, W, C).permute(0, 3, 1, 2).contiguous()

        if self.gamma is not None:
            gamma = self.gamma.view(1, -1, 1, 1)
            t = gamma * t + (1 - gamma) * shortcut
        else:
            t = t + shortcut

        t = torch.clamp(t, self.t_min, self.t_max)
        return t

# ------------------------------------------------------------
# 3. Spiking Downsample (with learnable shift D)
# ------------------------------------------------------------
class SpikingDownsample(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, padding=0,
                 t_min=0.0, t_max=1.0, temperature_init=1.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.t_min = t_min
        self.t_max = t_max
        self.temperature = nn.Parameter(torch.tensor(temperature_init))
        self.D = nn.Parameter(torch.zeros(out_ch))          # per‑channel shift

    def forward(self, t):
        weight = self.conv.weight * self.temperature
        t = F.conv2d(t, weight, stride=self.conv.stride, padding=self.conv.padding)
        t = t + self.D.view(1, -1, 1, 1)                     # add shift
        t = self.t_max - torch.relu(t)
        return torch.clamp(t, self.t_min, self.t_max)

# ------------------------------------------------------------
# 4. Full Spiking ConvNeXt
# ------------------------------------------------------------
class SpikingConvNeXt(nn.Module):
    def __init__(self, in_chans=3, num_classes=10,
                 dims=(64, 128, 256, 512),
                 depths=(2, 2, 4, 2),
                 t_min=0.0, t_max=1.0,
                 drop_path_rate=0.0,
                 layer_scale_init_value=1e-6,
                 temperature_init=1.0):
        super().__init__()
        self.t_min = t_min
        self.t_max = t_max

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

        dp_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cur = 0
        self.stages = nn.ModuleList()
        for i in range(4):
            blocks = []
            for j in range(depths[i]):
                blocks.append(
                    SpikingBlock(dim=dims[i], t_min=t_min, t_max=t_max,
                                 layer_scale_init_value=layer_scale_init_value,
                                 temperature_init=temperature_init)
                )
            self.stages.append(nn.Sequential(*blocks))
            cur += depths[i]

        self.head_scale = nn.Parameter(torch.ones(dims[-1]) * 10.0)
        self.head_bias = nn.Parameter(torch.zeros(dims[-1]))
        self.head = nn.Linear(dims[-1], num_classes, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)

    def forward_features(self, t):
        for i in range(4):
            t = self.downsample_layers[i](t)
            t = self.stages[i](t)
        return t.mean([-2, -1])

    def forward(self, x):
        t = self.t_max * (1.0 - x)
        t = torch.clamp(t, self.t_min, self.t_max)
        t_pool = self.forward_features(t)
        feat = self.t_max - t_pool
        feat = self.head_scale * feat + self.head_bias
        return self.head(feat)

# ------------------------------------------------------------
# 5. ANN definition (for weight loading)
# ------------------------------------------------------------
class BlockReLU(nn.Module):
    def __init__(self, dim, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.pwconv1 = nn.Linear(dim, 4 * dim, bias=False)
        self.act = nn.ReLU()
        self.pwconv2 = nn.Linear(4 * dim, dim, bias=False)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim)) if layer_scale_init_value > 0 else None

    def forward(self, x):
        inp = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        return inp + x

class ConvNeXtANN(nn.Module):
    def __init__(self, in_chans=3, num_classes=10,
                 depths=(2,2,4,2), dims=(64,128,256,512),
                 layer_scale_init_value=1e-6):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Conv2d(in_chans, dims[0], kernel_size=3, stride=2, padding=1, bias=False)
        )
        for i in range(3):
            self.downsample_layers.append(
                nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2, bias=False)
            )
        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.Sequential(*[
                BlockReLU(dims[i], layer_scale_init_value) for _ in range(depths[i])
            ])
            self.stages.append(stage)
        self.head = nn.Linear(dims[-1], num_classes, bias=False)

    def forward(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        x = x.mean([-2, -1])
        return self.head(x)

# ------------------------------------------------------------
# 6. Weight transfer
# ------------------------------------------------------------
def transfer_weights(ann, snn):
    for i in range(4):
        snn.downsample_layers[i].conv.weight.data.copy_(ann.downsample_layers[i].weight.data)
    for i in range(4):
        for j, (a_blk, s_blk) in enumerate(zip(ann.stages[i], snn.stages[i])):
            s_blk.dwconv.load_state_dict(a_blk.dwconv.state_dict())
            s_blk.pw1.load_state_dict(a_blk.pwconv1.state_dict())
            s_blk.pw2.load_state_dict(a_blk.pwconv2.state_dict())
            if s_blk.gamma is not None and a_blk.gamma is not None:
                s_blk.gamma.data.copy_(a_blk.gamma.data)
    snn.head.load_state_dict(ann.head.state_dict())

# ------------------------------------------------------------
# 7. Main training
# ------------------------------------------------------------
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    batch_size = 1024
    epochs = 50
    lr = 5e-5
    weight_decay = 1e-5
    ann_ckpt = './ann_matched_results/ann_best.pth'

    # Data
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    transform_test = transforms.Compose([transforms.ToTensor()])
    data_path = './dataset'
    train_set = datasets.ImageFolder(os.path.join(data_path, 'train'), transform=transform_train)
    test_set = datasets.ImageFolder(os.path.join(data_path, 'test'), transform=transform_test)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    # ANN
    ann = ConvNeXtANN(num_classes=10, dims=(64,128,256,512), depths=(2,2,4,2))
    ckpt = torch.load(ann_ckpt, map_location='cpu', weights_only=True)
    ann.load_state_dict(ckpt['model_state_dict'], strict=False)
    ann.to(device)
    ann.eval()

    # SNN
    snn = SpikingConvNeXt(num_classes=10, dims=(64,128,256,512), depths=(2,2,4,2),
                          t_min=0.0, t_max=1.0, temperature_init=1.0)
    transfer_weights(ann, snn)
    snn.to(device)

    # Set gamma to 1.0
    with torch.no_grad():
        for stage in snn.stages:
            for blk in stage:
                if blk.gamma is not None:
                    blk.gamma.fill_(1.0)

    # --- Calibrate D shifts ---
    # --- Increase stem temperature to amplify the small conv outputs ---
    with torch.no_grad():
        snn.downsample_layers[0].temperature.fill_(20.0)   # 5× larger conv outputs
        snn.downsample_layers[1].temperature.fill_(4.0)
        snn.downsample_layers[2].temperature.fill_(4.0)
        snn.downsample_layers[3].temperature.fill_(4.0)
        for stage in snn.stages:
            for blk in stage:
                blk.temperature.fill_(2.0)




    print("Calibrating downsample shifts...")
    with torch.no_grad():
        sample, _ = next(iter(train_loader))
        sample = sample.to(device)
        t = snn.t_max * (1.0 - sample)
        t = torch.clamp(t, snn.t_min, snn.t_max)
        for i, ds in enumerate(snn.downsample_layers):
            w = ds.conv.weight * ds.temperature
            raw = F.conv2d(t, w, stride=ds.conv.stride, padding=ds.conv.padding)
            # Compute mean and std per channel
            m = raw.mean(dim=[0,2,3])
            s = raw.std(dim=[0,2,3])
            # Set D so that mean(raw+D) = 0.5 * std  → ~70% positive
            target_mean = 0.5 * s
            ds.D.data = -m + target_mean
            print(f"  ds{i} D mean: {ds.D.mean().item():.3f}, target mean: {target_mean.mean().item():.3f}")
            # forward pass for next layer
            t = ds(t)

    # ------------------------------------------------------------
    # DEBUG BLOCK
    # ------------------------------------------------------------
    print("\n" + "="*60)
    print("DEBUGGING FORWARD PASS")
    print("="*60)

    debug_loader = DataLoader(test_set, batch_size=8, shuffle=True, num_workers=0)
    imgs, labels = next(iter(debug_loader))
    imgs, labels = imgs.to(device), labels.to(device)

    with torch.no_grad():
        ann_out = ann(imgs)
    print(f"ANN output shape: {ann_out.shape}, range: [{ann_out.min().item():.3f}, {ann_out.max().item():.3f}]")
    print(f"ANN top-1 pred: {ann_out.argmax(1).tolist()}, true: {labels.tolist()}")

    snn.eval()
    with torch.no_grad():
        t_input = snn.t_max * (1.0 - imgs)
        t_input = torch.clamp(t_input, snn.t_min, snn.t_max)
        print(f"\nInput spike times: min={t_input.min().item():.4f}, max={t_input.max().item():.4f}, mean={t_input.mean().item():.4f}")

        t = snn.downsample_layers[0](t_input)
        print(f"After stem (ds0): min={t.min().item():.4f}, max={t.max().item():.4f}, mean={t.mean().item():.4f}")

        # --- Detailed stem debug ---
        t0 = t_input[0:1]
        stem = snn.downsample_layers[0]
        weight_scaled = stem.conv.weight * stem.temperature
        raw_conv = F.conv2d(t0, weight_scaled, stride=2, padding=1)
        raw_with_D = raw_conv + stem.D.view(1, -1, 1, 1)
        print(f"\n[Stem Debug]")
        print(f"  temperature: {stem.temperature.item():.6f}")
        print(f"  raw conv (no D): min={raw_conv.min().item():.4f}, max={raw_conv.max().item():.4f}, mean={raw_conv.mean().item():.4f}")
        print(f"  raw+D: min={raw_with_D.min().item():.4f}, max={raw_with_D.max().item():.4f}, mean={raw_with_D.mean().item():.4f}")
        relu_out = torch.relu(raw_with_D)
        print(f"  relu output stats: min={relu_out.min().item():.4f}, max={relu_out.max().item():.4f}, mean={relu_out.mean().item():.4f}")
        t_out = stem.t_max - relu_out
        print(f"  after t_max - relu: min={t_out.min().item():.4f}, max={t_out.max().item():.4f}, mean={t_out.mean().item():.4f}")
        t_out_clamped = torch.clamp(t_out, stem.t_min, stem.t_max)
        print(f"  after clamp: min={t_out_clamped.min().item():.4f}, max={t_out_clamped.max().item():.4f}, mean={t_out_clamped.mean().item():.4f}")
        # --------------------------

        t = snn.stages[0](t)
        print(f"After stage0: min={t.min().item():.4f}, max={t.max().item():.4f}, mean={t.mean().item():.4f}")

        for i in range(1, 4):
            t = snn.downsample_layers[i](t)
            t = snn.stages[i](t)
            print(f"After stage{i}: min={t.min().item():.4f}, max={t.max().item():.4f}, mean={t.mean().item():.4f}")

        t_pool = t.mean([-2, -1])
        print(f"\nFinal t_pool: min={t_pool.min().item():.4f}, max={t_pool.max().item():.4f}, mean={t_pool.mean().item():.4f}")

        logits = snn(imgs)
        print(f"SNN output shape: {logits.shape}, range: [{logits.min().item():.3f}, {logits.max().item():.3f}]")
        print(f"SNN top-1 pred: {logits.argmax(1).tolist()}, true: {labels.tolist()}")

        print("\nPer-sample comparison (ANN logits vs SNN logits):")
        for i in range(min(8, imgs.size(0))):
            ann_pred = ann_out[i].argmax().item()
            snn_pred = logits[i].argmax().item()
            match = "✓" if ann_pred == snn_pred else "✗"
            print(f"  Sample {i}: True={labels[i].item()}, ANN pred={ann_pred}, SNN pred={snn_pred} {match}")
    print("="*60 + "\n")

    # ------------------------------------------------------------
    # Two-phase training
    # ------------------------------------------------------------
    # Phase 1: train only head / temperature / D / head_scale / head_bias
    for name, param in snn.named_parameters():
        if any(x in name for x in ['head', 'temperature', 'head_scale', 'head_bias', 'D']):
            param.requires_grad = True
        else:
            param.requires_grad = False

    phase1_opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, snn.parameters()),
                                   lr=1e-3, weight_decay=0)
    criterion = nn.CrossEntropyLoss()
    print("Phase 1: training head, scales, temperatures, D...")
    for epoch in range(3):
        snn.train()
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            phase1_opt.zero_grad()
            outputs = snn(imgs)
            loss = criterion(outputs, targets)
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
        print(f"Phase 1, Epoch {epoch+1}: Test Acc: {100.*correct/total:.2f}%")

    # Phase 2: fine-tune all
    for param in snn.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(snn.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    for epoch in range(epochs):
        snn.train()
        train_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for imgs, targets in pbar:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = snn(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            pred = outputs.argmax(1)
            correct += (pred == targets).sum().item()
            total += targets.size(0)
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
            torch.save({'epoch': epoch, 'model_state_dict': snn.state_dict(), 'accuracy': test_acc}, 'best_snn.pth')
            print(f'  ✓ Saved new best model (acc: {test_acc:.2f}%)')

    print(f'Training finished. Best accuracy: {best_acc:.2f}%')

if __name__ == '__main__':
    main()