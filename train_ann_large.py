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
torch.backends.cudnn.benchmark = True
# -------------------------------------------------------------------
# ConvNeXt Block with BatchNorm + ReLU (same architecture, ReLU instead of GELU)
# -------------------------------------------------------------------
class SpikeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold):
        ctx.save_for_backward(x, threshold)
        return (x >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        x, threshold = ctx.saved_tensors
        alpha = 10.0  # steepness of the surrogate

        # Surrogate: sigmoid(alpha*(x - threshold))
        # Derivative w.r.t x: alpha * sig * (1 - sig)
        sig = torch.sigmoid(alpha * (x - threshold))
        d_sig = alpha * sig * (1 - sig)

        # Gradient for x: grad_output * d_sig
        grad_input = grad_output * d_sig

        # Gradient for threshold: - grad_output * d_sig
        grad_threshold = - grad_output * d_sig

        # sum over batch/spatial dims (keep as scalar per forward pass, but we'll reduce in SpikeAct)
        # The threshold is a single scalar parameter per layer, so we sum over all other dimensions.
        # However, autograd expects gradients of the same shape as threshold; we'll reduce inside SpikeAct.
        return grad_input, grad_threshold



class LIFSpike(nn.Module):
    def __init__(self, threshold=0.5, tau=2.0, name=""):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(threshold))
        self.tau = tau
        self.name = name
        self.mem = None
        self.leak = nn.Parameter(torch.tensor(0.9))  # or per-layer

        # Use buffers so they are on the correct device and part of the module's state
        self.register_buffer('spike_sum', torch.tensor(0.0))
        self.register_buffer('total_elements', torch.tensor(0.0))
        self.register_buffer('step_counter', torch.tensor(0, dtype=torch.long))

    def reset(self):
        self.mem = None

    def reset_stats(self):
        self.spike_sum.zero_()
        self.total_elements.zero_()
        self.step_counter.zero_()

    def get_rate(self):
        if self.total_elements == 0:
            return 0.0
        return (self.spike_sum / self.total_elements).item()   # only here we move to CPU

    def forward(self, x):
        if self.mem is None:
            self.mem = torch.zeros_like(x)
        # self.mem = self.mem * (1 - 1.0 / self.tau) + x

        leak_clamped = torch.clamp(self.leak, 0.5, 0.99)
        self.mem = self.mem * leak_clamped + x

    


        
        th = torch.clamp(self.threshold, min=0.01, max=2.0)  
        
        spike = SpikeFunction.apply(self.mem, th)
        self.last_spike = spike.detach()
       
        self.mem = self.mem * (1 - spike)  # Simplified reset
        
        self.spike_sum += spike.sum()
        self.total_elements += spike.numel()
        self.step_counter += 1
        
        return spike
    
class SpikeAct(nn.Module):
    def __init__(self, threshold=0.5, name=""):
        super().__init__()
        self.threshold = nn.Parameter(torch.tensor(threshold))
        self.name = name

        self.spike_sum = 0.0
        self.total_elements = 0
        self.register_buffer('step_counter', torch.tensor(0, dtype=torch.long))

    def reset_stats(self):
        self.spike_sum = 0.0
        self.total_elements = 0
        self.step_counter.zero_()

    def get_rate(self):
        if self.total_elements == 0:
            return 0.0
        return self.spike_sum / self.total_elements

    def forward(self, x):
        # Clamp threshold to a small positive range for stability (optional)
        # th = torch.clamp(self.threshold, min=0.01, max=2.0)   NEW
        th = torch.clamp(self.threshold, min=0.01, max=0.65) 
        spikes = SpikeFunction.apply(x, th)

        # Record statistics (detached to not affect graph)
        with torch.no_grad():
            self.spike_sum += spikes.sum().item()
            self.total_elements += spikes.numel()
            self.step_counter += 1

        return spikes

class BlockBN(nn.Module):
    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = LIFSpike(name="block_relu") #nn.ReLU()                # Changed from GELU to ReLU
        # self.act = SpikeAct(name="block_relu") #nn.ReLU()                # Changed from GELU to ReLU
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
            LIFSpike(threshold=0.3,name='stem')
            # nn.ReLU()                         # ReLU here as well
        )

        # Downsample layers
        self.downsample_layers = nn.ModuleList()
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2, bias=False),
                    nn.BatchNorm2d(dims[i+1]),
                    LIFSpike(threshold=0.3, name=f"stage{i}_block{i}")
                    # SpikeAct(threshold=0.3, name=f"stage{i}_block{i}")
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

    # def forward(self, x, T=4):
    #     x = 1-x
    #     x = self.stem(x)
    #     for i in range(4):
    #         if i > 0:
    #             x = self.downsample_layers[i-1](x)
    #         x = self.stages[i](x)
    #     x = x.mean([-2, -1])
    #     return self.head(x)
    # def forward(self, x, T=4):
    #     x = 1 - x
    #     for m in self.modules():
    #         if isinstance(m, LIFSpike):
    #             m.reset()
    #     out_spikes = []
    #     for t in range(T):
    #         xt = self.stem(x)
    #         for i in range(4):
    #             if i > 0:
    #                 xt = self.downsample_layers[i-1](xt)
    #             xt = self.stages[i](xt)
    #         out_spikes.append(xt)
    #     out = torch.stack(out_spikes).mean(dim=0)
    #     out = out.mean([-2, -1])
    #     return self.head(out)
    # def forward(self, x, T=4):
    #     x = 1 - x
    #     # Reset all LIF membranes before each sample
    #     for m in self.modules():
    #         if isinstance(m, LIFSpike):
    #             m.reset()
    #     out_spikes = []
    #     for t in range(T):
    #         xt = self.stem(x)          # same input image every step
    #         for i in range(4):
    #             if i > 0:
    #                 xt = self.downsample_layers[i-1](xt)
    #             xt = self.stages[i](xt)
    #         out_spikes.append(xt)
    #     out = torch.stack(out_spikes).mean(dim=0)   # temporal average
    #     out = out.mean([-2, -1])                    # GAP
    #     return self.head(out)

    # def forward(self, x, T=4):


    #     # reset LIF
    #     for m in self.modules():
    #         if isinstance(m, LIFSpike):
    #             m.reset()

    #     # TTFS encoding (IMPORTANT)
    #     spike_time = torch.round((1 - x) * (T - 1)).long()

    #     out_spikes = []

    #     for t in range(T):

    #         # spike input at time t
    #         xt = (spike_time == t).float()

    #         # pass through network
    #         xt = self.stem(xt)

    #         for i in range(4):
    #             if i > 0:
    #                 xt = self.downsample_layers[i-1](xt)
    #             xt = self.stages[i](xt)

    #         out_spikes.append(xt)

    #     out = torch.stack(out_spikes).mean(dim=0)
    #     out = out.mean([-2, -1])
    #     return self.head(out)
    
    def rate_encode(self, x, T):
        x = x.unsqueeze(0).repeat(T, 1, 1, 1, 1)
        # Add small noise for regularization, but keep spike probability consistent
        noise = torch.randn_like(x) * 0.02
        spikes = torch.bernoulli(torch.clamp(x + noise, 0, 1))
        return spikes

    def forward(self, x, T=4):

    # reset LIF
        for m in self.modules():
            if isinstance(m, LIFSpike):
                m.reset()

        # RATE ENCODING
        spike_train = self.rate_encode(x, T)

        out_spikes = []

        for t in range(T):

            xt = spike_train[t]

            xt = self.stem(xt)

            for i in range(4):
                if i > 0:
                    xt = self.downsample_layers[i-1](xt)
                xt = self.stages[i](xt)

            out_spikes.append(xt)

        out = torch.stack(out_spikes).mean(dim=0)
        out = out.mean([-2, -1])

        return self.head(out)

def compute_grad_norm(model):
    total_norm = 0.0

    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.detach().data.norm(2)
            total_norm += param_norm.item() ** 2

    total_norm = total_norm ** 0.5

    return total_norm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', default=264, type=int)
    parser.add_argument('--epochs', default=600, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)          # Lower LR for fine‑tuning
    parser.add_argument('--min_lr', default=1e-6, type=float)
    parser.add_argument('--weight_decay', default=5e-5, type=float)
    parser.add_argument('--data_path', default='./dataset', type=str)
    parser.add_argument('--warmup_aug', action='store_true', default=False)
    parser.add_argument('--output_dir', default='./Weights/snn14_rate_results', type=str)
    parser.add_argument('--gelu_ckpt', default='./Weights/snn13_rate_results/checkpoint-22-acc72.97.pth', type=str,  # Path to GELU checkpoint
    # parser.add_argument('--gelu_ckpt', default='', type=str,  # Path to GELU checkpoint
                        help='Pretrained GELU model weights')
    parser.add_argument('--warmup_epochs', default=5, type=int)   # Shorter warmup for fine‑tuning
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.output_dir, exist_ok=True)

    # -------------------------------------------------------------------
    # Data: NO Normalization (to match SNN input range [0,1])
    # -------------------------------------------------------------------
    if args.warmup_aug:
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            # no RandAugment, no RandomErasing
        ])
    else:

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
    # mixup_fn = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0,
    #                  label_smoothing=0.1, num_classes=10)
    # Reduce mixup
    mixup_fn = Mixup(
        mixup_alpha=0.5,
        cutmix_alpha=0.8,
        prob=0.8,               # apply 80% of the time
        label_smoothing=0.1,
        num_classes=10
    )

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
        # strict=False ignores missing keys (new thresholds/counters)
        missing_keys, unexpected_keys = model.load_state_dict(ckpt['model_state_dict'], strict=False)

        print(f"Missing keys (will be initialized): {len(missing_keys)}")
        print(f"Unexpected keys (should be 0): {len(unexpected_keys)}")

        # Optionally, manually set all learnable thresholds to a specific value
        # for name, module in model.named_modules():
        #     if isinstance(module, SpikeAct):
        #         if 'stages.1' in name or 'stages.2' in name:
        #             module.threshold.data.fill_(0.3)

        # for name, module in model.named_modules():
        #     if isinstance(module, SpikeAct):
        #         module.threshold.data.fill_(0.5)   # or any value you prefer
        #         module.step_counter.zero_()        # already 0, but safe
        # print("Weights loaded successfully. Thresholds set to 0.5.")

    # -------------------------------------------------------------------
    # Optimizer & scheduler (fine‑tuning settings)
    # -------------------------------------------------------------------
    # optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    # Separate threshold parameters from the rest
    threshold_params = []
    other_params = []
    for name, p in model.named_parameters():
        if 'threshold' in name:
            threshold_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW([
        {'params': other_params, 'lr': args.lr},
        {'params': threshold_params, 'lr': args.lr }   # 10x LR for thresholds
    ], weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    

    best_acc = 0.0
    plateau_counter = 0
    best_acc = 0.0
    threshold_decay_factor = 0.9   # reduce thresholds by 5% each time
    patience = 5   

    for epoch in range(args.epochs):
        model.train()
        train_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')

        # --- Reset spike statistics at start of epoch ---
        for m in model.modules():
            if isinstance(m, LIFSpike):
                m.reset_stats()

        for imgs, targets in pbar:
            imgs, targets = imgs.to(device), targets.to(device)
            imgs, targets = mixup_fn(imgs, targets)

            optimizer.zero_grad()
            outputs = model(imgs)
##################### RATE LOSS #####################
            rate_loss = 0.0
            count = 0

            for name, module in model.named_modules():
                if isinstance(module, LIFSpike) and hasattr(module, "last_spike"):
                    rate = module.last_spike.float().mean()

                    if 'stages.1' in name or 'stages.2' in name:
                        target = 0.20
                    else:
                        target = 0.15

                    rate_loss += F.relu(rate - target) ** 2
                    count += 1

            if count > 0:
                rate_loss = rate_loss / count

            # loss = criterion(outputs, targets) + 0.05 * rate_loss   # weight 0.05
            # Inside the batch loop, after computing outputs
            # rate_loss = 0.0
            # count = 0
            # for name, module in model.named_modules():
            #     if isinstance(module, LIFSpike):
            #         if 'stages.1' in name or 'stages.2' in name:
            #             rate = module.get_rate()
            #             rate_loss += max(0.0, 0.20 - rate) ** 2   # target 0.20
            #             count += 1
            #         elif 'stages.0' in name:
            #             rate = module.get_rate()
            #             rate_loss += max(0.0, 0.15 - rate) ** 2   # target 0.15
            #             count += 1
            # if count > 0:
            #     rate_loss /= count

            # loss = criterion(outputs, targets) + 0.1 * rate_loss

            # loss = criterion(outputs, targets) 

            # loss = criterion(outputs, targets)+ 0.1 * rate_loss
            
            loss = criterion(outputs, targets) +  rate_loss   # adjust weight

###############################################################
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            pred = outputs.argmax(1)
            hard_targets = targets.argmax(1) if len(targets.shape) > 1 else targets
            correct += (pred == hard_targets).sum().item()
            total += imgs.size(0)

            current_lr = optimizer.param_groups[0]['lr']
            # grad_norm = compute_grad_norm(model)

            # --- Live rate: use the last batch's rate (or a running average) ---
            # Here we show the rate of a representative layer (e.g., first stage)
            # Compute overall stats
            

            # live_rate = {}
            # for name, module in model.named_modules():
            #     if isinstance(module, SpikeAct) and name.endswith('act'):  # pick one key layer
            #         live_rate[name] = module.get_rate()
            #         break   # just one for brevity; you can keep a dict
            
            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'rate_loss': f'{rate_loss:.3f}',
                'acc': f'{100.*correct/total:.2f}%',
                # 'grad': f'{grad_norm:.2f}',
                'lr': f'{current_lr:.2e}',
                # **{f'r_{k.split(".")[-1]}': f'{v:.2f}' for k, v in live_rate.items()}
            })
      


        scheduler.step()

        # --- Epoch-end statistics: aggregate all spikes seen during the epoch ---
        epoch_rates = {}
        epoch_thresholds = {}
        for name, module in model.named_modules():
            if isinstance(module, LIFSpike):
                epoch_rates[name] = module.get_rate()       # average over the whole epoch
                epoch_thresholds[name] = module.threshold.item()

        print(f"Epoch {epoch+1} Spike Rates:")
        for name, rate in epoch_rates.items():
            th = epoch_thresholds[name]
            print(f"  {name:30s} | rate: {rate:.3f} | thresh: {th:.3f}")
        
        rates_list = [r for r in epoch_rates.values()]
        overall_rate = sum(rates_list) / len(rates_list) if rates_list else 0.0
        overall_sparsity = 1.0 - overall_rate
        print(f"  OVERALL SPIKE RATE: {overall_rate:.3f} | SPARSITY: {overall_sparsity:.3f}")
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
       
            plateau_counter = 0
            path = os.path.join(args.output_dir, f'checkpoint-{epoch}-acc{test_acc:.2f}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'accuracy': test_acc,
            }, path)
            print(f'  ✓ Saved best model (acc: {test_acc:.2f}%)')
        else:
            plateau_counter += 1

        if plateau_counter >= patience:
            print(f"Accuracy plateaued for {patience} epochs – reducing thresholds")
            for m in model.modules():
                if isinstance(m, LIFSpike):
                    # Multiply threshold by a factor <1, but keep a minimum
                    m.threshold.data = torch.clamp(m.threshold.data * threshold_decay_factor, min=0.05)
            plateau_counter = 0   # reset counte
    print(f'Training complete. Best accuracy: {best_acc:.2f}%')


if __name__ == '__main__':
    main()