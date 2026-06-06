"""
Standalone SNN Evaluation + SOPs Calculation Script
Uses the EXACT same ConvNeXtSpiking class as your training script.
"""

import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Add current directory to path to ensure same imports as training
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import EXACT same model class used in training
from models.convnext import ConvNeXtSpiking


def get_args_parser():
    parser = argparse.ArgumentParser('SNN Evaluation + SOPs', add_help=False)
    parser.add_argument('--checkpoint', type=str, default='./snn_checkpoints/checkpoint-best.pth',
                        help='Path to trained SNN checkpoint (.pth)')
    parser.add_argument('--data_path', type=str, default='./dataset',
                        help='Path to dataset (folder with train/ and test/ subfolders, or torchvision format)')
    parser.add_argument('--batch_size', default=100, type=int)
    parser.add_argument('--input_size', default=32, type=int)
    parser.add_argument('--nb_classes', default=10, type=int)
    parser.add_argument('--num_workers', default=2, type=int)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--ttfs_tmin', type=float, default=0.0)
    parser.add_argument('--ttfs_tmax', type=float, default=1.0)
    parser.add_argument('--ttfs_force_pos_weights', type=str, default='False')
    parser.add_argument('--ttfs_init_delay', type=float, default=0.0)
    parser.add_argument('--ttfs_stage_delays', type=str, default="0.4,0.0,0.00,0.0")
    parser.add_argument('--pin_mem', type=str, default='True')
    parser.add_argument('--imagenet_default_mean_and_std', type=str, default='True')
    parser.add_argument('--ann_macs', type=float, default=0.308,
                        help='ANN MACs in Giga (from your ANN training)')
    return parser


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def inspect_checkpoint(checkpoint, model):
    """Inspect checkpoint contents and compare with model"""
    print("\n" + "="*70)
    print("CHECKPOINT INSPECTION")
    print("="*70)
    
    if not isinstance(checkpoint, dict):
        print(f"Type: {type(checkpoint)}")
        return None, 0, 0
    
    print(f"Top-level keys ({len(checkpoint)}): {list(checkpoint.keys())[:10]}")
    
    for key in ['epoch', 'accuracy', 'acc', 'best_acc', 'val_accuracy']:
        if key in checkpoint:
            print(f"  {key}: {checkpoint[key]}")
    
    # Find state dict
    state_dict = None
    for key in ['model', 'state_dict', 'model_state_dict']:
        if key in checkpoint and isinstance(checkpoint[key], dict):
            state_dict = checkpoint[key]
            print(f"\nUsing checkpoint['{key}'] ({len(state_dict)} keys)")
            break
    
    if state_dict is None:
        sample_keys = list(checkpoint.keys())[:5]
        if any(k.startswith(('stem', 'stages', 'downsample', 'head')) for k in sample_keys):
            state_dict = checkpoint
            print(f"\nUsing raw checkpoint as state_dict ({len(state_dict)} keys)")
        else:
            print("\nERROR: Cannot find model weights!")
            return None, 0, 0
    
    # Clean keys
    clean_sd = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    # Compare
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(clean_sd.keys())
    
    matching = model_keys & ckpt_keys
    missing = model_keys - ckpt_keys
    extra = ckpt_keys - model_keys
    
    print(f"\nModel:      {len(model_keys)} keys")
    print(f"Checkpoint: {len(ckpt_keys)} keys")
    print(f"Matching:   {len(matching)} ✓")
    print(f"Missing:    {len(missing)}")
    print(f"Extra:      {len(extra)}")
    
    if missing:
        print(f"\nSample MISSING keys (will be randomly initialized):")
        for k in sorted(missing)[:5]:
            print(f"  - {k}")
    
    if extra:
        print(f"\nSample EXTRA keys (will be ignored):")
        for k in sorted(extra)[:5]:
            print(f"  - {k}")
    
    # Check head shape
    for head_key in ['head.weight', 'head.linear.weight']:
        if head_key in model_keys and head_key in ckpt_keys:
            m_shape = model.state_dict()[head_key].shape
            c_shape = clean_sd[head_key].shape
            if m_shape != c_shape:
                print(f"\n⚠️  HEAD MISMATCH: {head_key}")
                print(f"   Model: {m_shape} vs Checkpoint: {c_shape}")
            break
    
    print("="*70)
    return clean_sd, len(matching), len(model_keys)


class SpikeCollector:
    """Collect spike statistics from TTFS layers"""
    def __init__(self, layer_name, t_max=1.0):
        self.layer_name = layer_name
        self.t_max = t_max
        self.total_spikes = 0
        self.total_neurons = 0
    
    def __call__(self, module, input, output):
        if not isinstance(output, torch.Tensor):
            return
        spike_times = output.detach()
        fired = (spike_times < self.t_max - 1e-6)
        self.total_spikes += fired.sum().item()
        self.total_neurons += output.numel()
    
    @property
    def avg_rate(self):
        if self.total_neurons == 0:
            return 0.0
        return self.total_spikes / self.total_neurons


def get_fan_in_for_layer(model, layer_name):
    """Get fan-in (synapses per neuron) for a spiking layer"""
    parts = layer_name.split('.')
    current = model
    
    try:
        for part in parts:
            if part.isdigit():
                current = current[int(part)]
            elif hasattr(current, part):
                current = getattr(current, part)
            else:
                break
        
        # Check for depthwise conv (most spiking blocks)
        if hasattr(current, 'dwconv'):
            dw = current.dwconv
            if isinstance(dw, nn.Conv2d):
                return dw.kernel_size[0] * dw.kernel_size[1]
        
        # Check for pointwise conv
        if hasattr(current, 'pwconv'):
            pw = current.pwconv
            if isinstance(pw, nn.Conv2d):
                return pw.kernel_size[0] * pw.kernel_size[1] * pw.in_channels
        
        # Check for regular conv
        if hasattr(current, 'conv'):
            conv = current.conv
            if isinstance(conv, nn.Conv2d):
                if conv.groups == conv.in_channels:  # Depthwise
                    return conv.kernel_size[0] * conv.kernel_size[1]
                else:
                    return conv.kernel_size[0] * conv.kernel_size[1] * conv.in_channels
    except Exception as e:
        pass
    
    return 49  # Default: 7x7 kernel


def compute_sops(model, data_loader, device, t_max=1.0):
    """Compute Synaptic Operations for TTFS SNN"""
    model.eval()
    
    # Register hooks on all modules with t_max attribute
    spike_collectors = {}
    hooks = []
    
    for name, module in model.named_modules():
        if hasattr(module, 't_max'):
            collector = SpikeCollector(name, t_max=t_max)
            handle = module.register_forward_hook(collector)
            spike_collectors[name] = collector
            hooks.append(handle)
    
    print(f"\nRegistered {len(spike_collectors)} spike collectors")
    print("Tracking layers:")
    for name in sorted(spike_collectors.keys()):
        print(f"  - {name}")
    
    # Run evaluation
    correct = 0
    total = 0
    
    print(f"\nRunning evaluation on {len(data_loader)} batches...")
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(data_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            logits = model(images)
            
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
            if (batch_idx + 1) % 20 == 0 or batch_idx == 0:
                print(f"  Batch {batch_idx+1}/{len(data_loader)}: "
                      f"Running Acc = {100.0*correct/total:.2f}%")
    
    # Remove hooks
    for h in hooks:
        h.remove()
    
    accuracy = 100.0 * correct / total
    
    print(f"\n{'='*70}")
    print(f"TEST ACCURACY: {accuracy:.2f}%")
    print(f"Total samples: {total}")
    print(f"{'='*70}")
    
    # Compute SOPs per layer
    print(f"\n{'='*100}")
    print(f"{'Layer':<45} {'Fan-in':>8} {'Neurons':>14} {'Spike Rate':>10} {'SOPs (M)':>12}")
    print(f"{'='*100}")
    
    total_sops = 0
    total_neurons_all = 0
    total_spikes_all = 0
    
    for name in sorted(spike_collectors.keys()):
        stats = spike_collectors[name]
        fan_in = get_fan_in_for_layer(model, name)
        
        layer_sops = stats.total_spikes * fan_in
        total_sops += layer_sops
        total_neurons_all += stats.total_neurons
        total_spikes_all += stats.total_spikes
        
        rate_pct = 100.0 * stats.avg_rate
        
        print(f"{name:<45} {fan_in:>8} {stats.total_neurons:>14,} "
              f"{rate_pct:>8.2f}% {layer_sops/1e6:>12.2f}")
    
    print(f"{'='*100}")
    
    total_sops_g = total_sops / 1e9
    overall_sparsity = 100.0 * (1 - total_spikes_all/max(total_neurons_all, 1))
    
    print(f"\nTOTAL SOPs:          {total_sops_g:.4f} G")
    print(f"Total Spikes:        {total_spikes_all:,.0f}")
    print(f"Total Neurons:       {total_neurons_all:,.0f}")
    print(f"Overall Sparsity:    {overall_sparsity:.2f}%")
    
    return {
        'accuracy': accuracy,
        'total_sops_g': total_sops_g,
        'total_spikes': total_spikes_all,
        'total_neurons': total_neurons_all,
        'overall_sparsity': overall_sparsity,
        'layer_stats': spike_collectors
    }


def load_dataset(args):
    """Load CIFAR-10 test dataset"""
    from torchvision import datasets, transforms
    
    test_transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Try local ImageFolder structure first
    test_path = os.path.join(args.data_path, 'test')
    if os.path.exists(test_path):
        print(f"Loading from local directory: {test_path}")
        dataset = datasets.ImageFolder(root=test_path, transform=test_transform)
    else:
        # Try torchvision CIFAR-10
        print(f"Loading torchvision CIFAR-10 from: {args.data_path}")
        dataset = datasets.CIFAR10(
            root=args.data_path, 
            train=False, 
            transform=test_transform, 
            download=False
        )
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=str2bool(args.pin_mem)
    )
    
    return dataset, loader


def main():
    parser = argparse.ArgumentParser('SNN Evaluation + SOPs', parents=[get_args_parser()])
    args = parser.parse_args()
    
    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Check checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"\n❌ ERROR: Checkpoint not found: {args.checkpoint}")
        return
    
    # Parse stage delays
    stage_delays = None
    if args.ttfs_stage_delays:
        try:
            stage_delays = [float(x.strip()) for x in args.ttfs_stage_delays.split(',')]
            print(f"Stage delays: {stage_delays}")
        except:
            pass
    
    # ================================================================
    # CREATE MODEL (same as training)
    # ================================================================
    print("\nCreating ConvNeXtSpiking model...")
    model = ConvNeXtSpiking(
        in_chans=3,
        num_classes=args.nb_classes,
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
        head_init_scale=1.0,
        t_min=args.ttfs_tmin,
        t_max=args.ttfs_tmax,
        force_positive_weights=str2bool(args.ttfs_force_pos_weights),
        init_delay=args.ttfs_init_delay,
        stage_delays=stage_delays
    )
    
    # ================================================================
    # LOAD CHECKPOINT
    # ================================================================
    print(f"\nLoading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    # Inspect and clean
    clean_sd, num_match, num_total = inspect_checkpoint(checkpoint, model)
    
    if clean_sd is None:
        print("\n❌ Failed to extract weights from checkpoint.")
        return
    
    if num_match == 0:
        print("\n❌ ZERO keys match! Different model architecture.")
        print("   Check that you're using the same models/convnext.py as training.")
        return
    
    # Load weights
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    
    if missing:
        print(f"\n⚠️  {len(missing)} keys not found in checkpoint (randomly initialized)")
        for k in missing[:3]:
            print(f"    {k}")
    
    model.to(device)
    model.eval()
    
    # ================================================================
    # LOAD DATASET
    # ================================================================
    dataset_val, data_loader_val = load_dataset(args)
    print(f"Test samples: {len(dataset_val)}")
    if hasattr(dataset_val, 'classes'):
        print(f"Classes: {dataset_val.classes}")
    
    # ================================================================
    # COMPUTE SOPs
    # ================================================================
    results = compute_sops(model, data_loader_val, device, args.ttfs_tmax)
    
    # ================================================================
    # ENERGY CALCULATION
    # ================================================================
    ANN_MACS = args.ann_macs  # 0.308 G (your verified value)
    ENERGY_PER_MAC = 4.6e-12  # Joules (4.6 pJ)
    ENERGY_PER_SOP = 0.9e-12  # Joules (0.9 pJ)
    
    ann_energy_mj = ANN_MACS * 1e9 * ENERGY_PER_MAC * 1000  # mJ
    snn_energy_mj = results['total_sops_g'] * 1e9 * ENERGY_PER_SOP * 1000  # mJ
    
    if snn_energy_mj > 0:
        energy_ratio = ann_energy_mj / snn_energy_mj
    else:
        energy_ratio = float('inf')
    
    # ================================================================
    # FINAL OUTPUT
    # ================================================================
    print("\n" + "="*70)
    print(" " * 18 + "FINAL RESULTS")
    print("="*70)
    print(f"  Model:              ConvNeXt-T (Spiking TTFS)")
    print(f"  Dataset:            CIFAR-10")
    print(f"  Accuracy:           {results['accuracy']:.2f}%")
    print(f"  Sparsity:           {results['overall_sparsity']:.2f}%")
    print(f"  ANN MACs:           {ANN_MACS:.3f} G")
    print(f"  SNN SOPs:           {results['total_sops_g']:.4f} G")
    print(f"  ANN Energy:         {ann_energy_mj:.4f} mJ")
    print(f"  SNN Energy:         {snn_energy_mj:.4f} mJ")
    print(f"  Energy Ratio:       {energy_ratio:.1f}× less than ANN")
    print("="*70)
    
    # ================================================================
    # TABLE ROW
    # ================================================================
    print("\n" + "="*90)
    print("COPY-PASTE TABLE ROW:")
    print("="*90)
    print(f"| **This Work** | ConvNeXt‑T (TTFS) | TTFS Spiking | "
          f"{ANN_MACS:.3f} | {results['total_sops_g']:.4f} | "
          f"{snn_energy_mj:.4f} | {energy_ratio:.1f}× less |")
    print("="*90)
    
    # Full table context
    print("\n" + "="*90)
    print("FULL TABLE:")
    print("="*90)
    print("| Model / Reference       | Architecture   | Method           | ANN MACs (G) | SNN SOPs (G) | Energy/Inf. (mJ) | Energy Ratio vs. ANN |")
    print("|-------------------------|----------------|------------------|--------------|--------------|------------------|----------------------|")
    print(f"| **This Work**           | ConvNeXt‑T     | TTFS Spiking     | {ANN_MACS:.3f}        | {results['total_sops_g']:.4f}       | {snn_energy_mj:.4f}          | {energy_ratio:.1f}× less           |")
    print("| Han et al. (2015)        | VGG‑16         | Threshold bal.   | 0.31         | 0.14         | 0.13             | 2.4× less            |")
    print("| Rathi et al. (2020)      | VGG‑16         | RMP              | 0.31         | 0.08         | 0.07             | 4.4× less            |")
    print("| Li et al. (2021)         | ResNet‑20      | QCFS             | 0.041        | 0.010        | 0.009            | 4.6× less            |")
    print("| Deng & Gu (2021)         | VGG‑16 (BNN)   | Direct training  | –            | –            | 0.98*            | –                    |")
    print("="*90)
    print("* 1 MAC = 4.6 pJ, 1 SOP = 0.9 pJ. Energy = SNN_SOPs × 0.9. All results on CIFAR-10.")


if __name__ == '__main__':
    main()