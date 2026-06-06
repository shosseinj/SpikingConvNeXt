# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import argparse
import datetime
import numpy as np
import time
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import json
import os

from pathlib import Path
import warnings
# Suppress timm deprecation FutureWarnings and convnext registry overwrite UserWarnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, message=r"Overwriting convnext_.*")

from timm.data.mixup import Mixup
from timm.models import create_model
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.utils import ModelEma
from optim_factory import create_optimizer, LayerDecayValueAssigner

from datasets import build_dataset
from engine import train_one_epoch, evaluate

from utils import NativeScalerWithGradNormCount as NativeScaler
import utils
from collections import defaultdict



class SparsityHook:
    """Hook to record spike times and compute sparsity per layer."""
    def __init__(self, layer_name, t_max=1.0):
        self.layer_name = layer_name
        self.t_max = t_max
        self.spike_times = []
        self.sparsity = 0.0

    def __call__(self, module, input, output):
        # output is spike_times tensor (batch, ...)
        if isinstance(output, torch.Tensor):
            spike_times = output.detach()
            # count neurons where spike_time == t_max (never spiked)
            silent = (spike_times >= self.t_max - 1e-6).float()
            sparsity = silent.mean().item()
            self.sparsity = sparsity
            self.spike_times.append(spike_times)




def str2bool(v):
    """
    Converts string to bool type; enables command line 
    arguments in the format of '--arg1 true --arg2 false'
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')





def load_ann_weights_to_snn(model, ann_checkpoint_path):
    """Load pretrained ANN weights into Spiking model with proper name mapping"""
    print(f"\n{'='*80}")
    print(f"LOADING ANN WEIGHTS FROM: {ann_checkpoint_path}")
    print(f"{'='*80}")
    
    checkpoint = torch.load(ann_checkpoint_path, map_location='cpu')
    
    # Extract state dict
    if 'model_state_dict' in checkpoint:
        ann_state_dict = checkpoint['model_state_dict']
        print("Using checkpoint['model_state_dict']")
    elif 'model' in checkpoint:
        ann_state_dict = checkpoint['model']
        print("Using checkpoint['model']")
    else:
        ann_state_dict = checkpoint
        print("Using checkpoint directly")
    
    # Get SNN state dict
    snn_state_dict = model.state_dict()
    
    # Create mapping dictionary
    loaded_weights = 0
    
    # First, try direct matching for simple keys
    direct_match_keys = ['head.weight', 'head.bias']
    for key in direct_match_keys:
        if key in ann_state_dict and key in snn_state_dict:
            if ann_state_dict[key].shape == snn_state_dict[key].shape:
                snn_state_dict[key] = ann_state_dict[key].clone()
                loaded_weights += 1
                print(f"  ✓ LOADED (direct): {key}")
    
    # Map downsample layers: ANN: downsample_layers.X.0.weight -> SNN: downsample_layers.X.conv.weight
    import re
    for name, param in ann_state_dict.items():
        # Skip batch norm parameters
        if any(x in name for x in ['running_mean', 'running_var', 'num_batches_tracked', 'bn', 'BatchNorm']):
            continue
        
        # Skip GELU (no parameters)
        if 'act' in name or 'GELU' in name:
            continue
        
        mapped_name = None
        
        # Map downsample layers (stem and intermediate)
        # ANN: downsample_layers.0.0.weight -> SNN: downsample_layers.0.conv.weight
        match = re.match(r'downsample_layers\.(\d+)\.0\.(weight|bias)', name)
        if match:
            layer_idx = match.group(1)
            param_type = match.group(2)
            mapped_name = f'downsample_layers.{layer_idx}.conv.{param_type}'
            print(f"  Mapping downsample: {name} -> {mapped_name}")
        
        # Map pointwise conv layers
        # ANN: stages.0.0.pwconv1.weight -> SNN: stages.0.0.pw1.weight
        elif 'pwconv1' in name:
            mapped_name = name.replace('pwconv1', 'pw1')
            print(f"  Mapping pwconv1: {name} -> {mapped_name}")
        
        elif 'pwconv2' in name:
            mapped_name = name.replace('pwconv2', 'pw2')
            print(f"  Mapping pwconv2: {name} -> {mapped_name}")
        
        # Map dwconv (already matches)
        elif 'dwconv' in name and 'stages' in name:
            mapped_name = name  # Keep as is
            print(f"  Using direct: {name}")
        
        # Map gamma (already matches)
        elif 'gamma' in name:
            mapped_name = name
            print(f"  Using direct: {name}")
        
        # If we have a mapped name, try to load it
        if mapped_name and mapped_name in snn_state_dict:
            if param.shape == snn_state_dict[mapped_name].shape:
                snn_state_dict[mapped_name] = param.clone()
                loaded_weights += 1
                print(f"    ✓ LOADED: {mapped_name} {tuple(param.shape)}")
            else:
                print(f"    ✗ SHAPE MISMATCH: {mapped_name} ANN{tuple(param.shape)} vs SNN{tuple(snn_state_dict[mapped_name].shape)}")
        
        # Also try direct match for keys that weren't mapped
        elif name in snn_state_dict and name not in direct_match_keys:
            if param.shape == snn_state_dict[name].shape:
                snn_state_dict[name] = param.clone()
                loaded_weights += 1
                print(f"  ✓ LOADED (direct): {name} {tuple(param.shape)}")
    
    # Load the weights
    model.load_state_dict(snn_state_dict, strict=False)
    
    print(f"\n{'='*80}")
    print(f"LOADING SUMMARY")
    print(f"{'='*80}")
    print(f"✓ Total loaded: {loaded_weights} weight tensors")
    
    # Verify critical weights were loaded
    print("\n--- Verifying critical weights ---")
    critical_weights = [
        'downsample_layers.0.conv.weight',
        'downsample_layers.1.conv.weight',
        'downsample_layers.2.conv.weight',
        'downsample_layers.3.conv.weight',
        'stages.0.0.pw1.weight',
        'stages.0.0.pw2.weight',
        'head.weight'
    ]
    for w in critical_weights:
        if w in snn_state_dict:
            print(f"  ✓ {w}: mean={snn_state_dict[w].mean().item():.6f}, std={snn_state_dict[w].std().item():.6f}")
        else:
            print(f"  ✗ {w}: NOT LOADED!")
    
    print(f"{'='*80}\n")
    
    return model



def get_args_parser():
    parser = argparse.ArgumentParser('ConvNeXt training and evaluation script for image classification', add_help=False)
    parser.add_argument('--batch_size', default=2048, type=int,
                        help='Per GPU batch size')
    parser.add_argument('--epochs', default=300, type=int)
    parser.add_argument('--update_freq', default=1, type=int,
                        help='gradient accumulation steps')

    # Model parameters
    parser.add_argument('--model', default='convnext_tiny', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--drop_path', type=float, default=0, metavar='PCT',
                        help='Drop path rate (default: 0.0)')
    parser.add_argument('--input_size', default=32, type=int,
                        help='image input size')
    parser.add_argument('--layer_scale_init_value', default=1e-6, type=float,
                        help="Layer scale initial values")

    # EMA related parameters
    parser.add_argument('--model_ema', type=str2bool, default=False)
    parser.add_argument('--model_ema_decay', type=float, default=0.9999, help='')
    parser.add_argument('--model_ema_force_cpu', type=str2bool, default=False, help='')
    parser.add_argument('--model_ema_eval', type=str2bool, default=False, help='Using ema to eval during training.')

    # Optimization parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--opt_eps', default=1e-8, type=float, metavar='EPSILON',
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+', metavar='BETA',
                        help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--clip_grad', default=1.0, type=float)  # Enable this
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight_decay', type=float, default=5e-5,
                        help='weight decay (default: 0.05)')
    parser.add_argument('--weight_decay_end', type=float, default=None, help="""Final value of the
        weight decay. We use a cosine schedule for WD and using a larger decay by
        the end of training improves performance for ViTs.""")

    parser.add_argument('--lr', default=0.005, type=float)  # Much lower
    parser.add_argument('--layer_decay', type=float, default=1.0)
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-6)')
    parser.add_argument('--warmup_epochs', type=int, default=3, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--warmup_steps', type=int, default=-1, metavar='N',
                        help='num of steps to warmup LR, will overload warmup_epochs if set > 0')

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=0.4, metavar='PCT',
                        help='Color jitter factor (default: 0.4)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.0,
                        help='Label smoothing (default: 0.1)')
    parser.add_argument('--train_interpolation', type=str, default='bicubic',
                        help='Training interpolation (random, bilinear, bicubic default: "bicubic")')

    # Evaluation parameters
    parser.add_argument('--crop_pct', type=float, default=None)

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', type=str2bool, default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0.8,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=1.0,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # * Finetuning params
    parser.add_argument('--finetune', default=True,
                        help='finetune from checkpoint')
    parser.add_argument('--head_init_scale', default=1.0, type=float,
                        help='classifier head initial scale, typically adjusted in fine-tuning')
    parser.add_argument('--model_key', default='model|module', type=str,
                        help='which key to load from saved state dict, usually model or model_ema')
    parser.add_argument('--model_prefix', default='', type=str)

    # Dataset parameters
    parser.add_argument('--data_path', default='./dataset/', type=str,
                        help='dataset path')
    parser.add_argument('--load_weights', default='', type=str,
    # parser.add_argument('--load_weights', default='./snn_checkpoints/checkpoint-best.pth/', type=str,
                        help='dataset path')
    parser.add_argument('--eval_data_path', default=None, type=str,
                        help='dataset path for evaluation')
    parser.add_argument('--nb_classes', default=1000, type=int,
                        help='number of the classification types')
    parser.add_argument('--imagenet_default_mean_and_std', type=str2bool, default=True)
    parser.add_argument('--data_set', default='CIFAR', choices=['CIFAR', 'IMNET', 'image_folder'],
                        type=str, help='ImageNet dataset path')
    parser.add_argument('--output_dir', default='./hossein_output32_32/',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default=None,
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--lambda_delay', type=float, default=0.001,
                    help='Delay regularization weight')
    parser.add_argument('--lambda_sparsity', type=float, default=0.02,
                        help='Sparsity regularization weight')



    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')
    parser.add_argument('--resume_hossein', default='',
                        help='resume from checkpoint')
    parser.add_argument('--auto_resume', type=str2bool, default=True)
    parser.add_argument('--save_ckpt', type=str2bool, default=True)
    parser.add_argument('--save_ckpt_freq', default=1, type=int)
    parser.add_argument('--save_ckpt_num', default=3, type=int)

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', type=str2bool, default=False,
                        help='Perform evaluation only')
    parser.add_argument('--model_summary', type=str2bool, default=True,
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', type=str2bool, default=True,
                        help='Enabling distributed evaluation')
    parser.add_argument('--disable_eval', type=str2bool, default=False,
                        help='Disabling evaluation during training')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--pin_mem', type=str2bool, default=True,
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', type=str2bool, default=False)
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    parser.add_argument('--use_amp', type=str2bool, default=False, 
                        help="Use PyTorch's AMP (Automatic Mixed Precision) or not")

    # Weights and Biases arguments
    parser.add_argument('--enable_wandb', type=str2bool, default=False,
                        help="enable logging to Weights and Biases")
    parser.add_argument('--project', default='convnext', type=str,
                        help="The name of the W&B project where you're sending the new run.")
    parser.add_argument('--wandb_ckpt', type=str2bool, default=False,
                        help="Save model checkpoints as W&B Artifacts.")
    parser.add_argument('--ttfs_convert', type=str2bool, default=True,
                        help="Save model checkpoints as W&B Artifacts.")
    parser.add_argument('--pretrained_ann', default='', type=str,
                    help='Path to pretrained ANN checkpoint to load into SNN')
    parser.add_argument('--spiking', type=str2bool, default=True,
                        help='Use ConvNeXt spiking (TTFS) variant instead of ANN')
    parser.add_argument('--ttfs_tmin', type=float, default=0.0, help='TTFS minimum time')
    parser.add_argument('--ttfs_tmax', type=float, default=1.0, help='TTFS maximum time')
    parser.add_argument('--nb_batches', type=int, default=None, help='Number of batches to evaluate (None=all)')

    return parser



def transfer_ann_to_snn(ann_model, snn_model):
    """
    Copy weights from a standard ConvNeXtANN (trained on CIFAR‑10)
    to a ConvNeXtSpikingIdentity model.
    """
    ann_dict = ann_model.state_dict()
    snn_dict = snn_model.state_dict()

    # 1. Head
    snn_dict['head.weight'] = ann_dict['head.weight'].clone()
    snn_dict['head.bias'] = ann_dict['head.bias'].clone()

    # 2. Down‑sample layers
    for i in range(4):
        # ANN downsampler: Sequential( Conv2d, BatchNorm, GELU ) → weight at index 0
        key_ann_conv = f'downsample_layers.{i}.0.weight'
        key_snn_conv = f'downsample_layers.{i}.conv.weight'
        snn_dict[key_snn_conv] = ann_dict[key_ann_conv].clone()

    # 3. Stage blocks
    for i in range(4):
        stage_len = len(snn_model.stages[i])
        for j in range(stage_len):
            prefix_ann = f'stages.{i}.{j}'
            prefix_snn = f'stages.{i}.{j}'

            # dwconv
            snn_dict[f'{prefix_snn}.dwconv.weight'] = ann_dict[f'{prefix_ann}.dwconv.weight'].clone()
            # pw1 / pwconv1
            snn_dict[f'{prefix_snn}.pw1.weight'] = ann_dict[f'{prefix_ann}.pwconv1.weight'].clone()
            snn_dict[f'{prefix_snn}.pw1.bias'] = ann_dict[f'{prefix_ann}.pwconv1.bias'].clone()
            # pw2 / pwconv2
            snn_dict[f'{prefix_snn}.pw2.weight'] = ann_dict[f'{prefix_ann}.pwconv2.weight'].clone()
            snn_dict[f'{prefix_snn}.pw2.bias'] = ann_dict[f'{prefix_ann}.pwconv2.bias'].clone()

            # gamma (if exists)
            if getattr(ann_model.stages[i][j], 'gamma', None) is not None:
                snn_dict[f'{prefix_snn}.gamma'] = ann_dict[f'{prefix_ann}.gamma'].clone()

    snn_model.load_state_dict(snn_dict)
    return snn_model


def main(args):
    utils.init_distributed_mode(args)
    print(args)
    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    dataset_train, args.nb_classes = build_dataset(is_train=True, args=args)
    if args.disable_eval:
        args.dist_eval = False
        dataset_val = None
    else:
        dataset_val, _ = build_dataset(is_train=False, args=args)

    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()

    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True, seed=args.seed,
    )
    print("Sampler_train = %s" % str(sampler_train))
    if args.dist_eval:
        if len(dataset_val) % num_tasks != 0:
            print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                    'This will slightly alter validation results as extra duplicate entries are added to achieve '
                    'equal num of samples per-process.')
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
    else:
        log_writer = None

    if global_rank == 0 and args.enable_wandb:
        wandb_logger = utils.WandbLogger(args)
    else:
        wandb_logger = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    if dataset_val is not None:
        data_loader_val = torch.utils.data.DataLoader(
            dataset_val, sampler=sampler_val,
            batch_size=int(1.5 * args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False
        )
    else:
        data_loader_val = None

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)

    if getattr(args, 'spiking', False):
        # instantiate spiking variant (shares weights with ConvNeXt)
        from models.convnext import  ConvNeXtSpikingIdentity
        # model = ConvNeXtSpiking(in_chans=3, num_classes=args.nb_classes,
        #                         drop_path_rate=args.drop_path,
        #                         layer_scale_init_value=args.layer_scale_init_value,
        #                         head_init_scale=args.head_init_scale,
        #                         t_min=args.ttfs_tmin, t_max=args.ttfs_tmax)
        # If a checkpoint is provided via --finetune, load it into the spiking model now.
        # This mirrors the finetune handling below but does it early for the spiking branch.
        # After model creation and weight loading
        model = ConvNeXtSpikingIdentity(
        in_chans=3,
        num_classes=args.nb_classes,
        # dims=(64, 128, 256, 512),          # must match your architecture
        depths=(2, 2, 4, 2),
        # drop_path_rate=args.drop_path,
        # layer_scale_init_value=args.layer_scale_init_value,
        # head_init_scale=args.head_init_scale,
        # t_min=args.ttfs_tmin,
        # t_max=args.ttfs_tmax
    )
        model = model.to(device)

    # If a pretrained ANN checkpoint is provided, load it
        if args.pretrained_ann:
            load_ann_weights_to_snn(model, args.pretrained_ann)
            # After loading weights, set gamma to 1.0 for better initial SNN forward
            if args.pretrained_ann and hasattr(model, 'stages'):
                with torch.no_grad():
                    for stage in model.stages:
                        for block in stage:
                            if hasattr(block, 'gamma') and block.gamma is not None:
                                block.gamma.fill_(1.0)
                print("Set all gamma values to 1.0 for better zero-shot SNN performance")
        model = model.to(device)

        # Ensure all buffers are on correct device
        for module in model.modules():
            if hasattr(module, 't_min_tensor'):
                module.t_min_tensor = module.t_min_tensor.to(device)
                module.t_max_tensor = module.t_max_tensor.to(device)
                
        if args.pretrained_ann and False:
            load_ann_weights_to_snn(model, args.pretrained_ann)
            # After load_ann_weights_to_snn, add:
            print("\n" + "="*80)
            print("QUICK FORWARD PASS TEST")
            print("="*80)
            with torch.no_grad():
                test_input = torch.randn(4, 3, 32, 32).cuda()
                test_output = model(test_input)
                print(f"Test output shape: {test_output.shape}")
                print(f"Test output range: [{test_output.min().item():.3f}, {test_output.max().item():.3f}]")
                print(f"Test output mean: {test_output.mean().item():.3f}")
                print(f"Test output std: {test_output.std().item():.3f}")
                
                # Check if outputs are diverse (not all the same)
                first_sample = test_output[0]
                second_sample = test_output[1]
                print(f"Difference between sample 0 and 1: {(first_sample - second_sample).abs().mean().item():.4f}")

                

        if args.load_weights and False:
            load_path = args.load_weights
            print("Requested to load weights from: %s" % load_path)
            # normalize and strip trailing separators
            load_path = os.path.normpath(load_path)
            # if a directory was provided, try to find the most recent .pth/.pt file inside
            if os.path.isdir(load_path):
                cand = [os.path.join(load_path, f) for f in os.listdir(load_path)
                        if f.lower().endswith(('.pth', '.pt'))]
                if len(cand) == 0:
                    raise FileNotFoundError(f"No checkpoint files (.pth/.pt) found in directory: {load_path}")
                # choose the most recently modified checkpoint
                load_path = sorted(cand, key=os.path.getmtime)[-1]
                print(f"Found checkpoint in directory, using: {load_path}")

            if not os.path.isfile(load_path):
                raise FileNotFoundError(f"Checkpoint file not found: {load_path}")

            checkpoint = torch.load(load_path, map_location='cpu')

            # If the checkpoint is a dict with nested model keys (e.g. {'model': ..., 'optimizer': ...}),
            # extract the actual state_dict using args.model_key (same logic as finetune handling).
            checkpoint_model = None
            for model_key in args.model_key.split('|'):
                if model_key in checkpoint:
                    checkpoint_model = checkpoint[model_key]
                    print(f"Load state_dict from checkpoint key = {model_key}")
                    break
            if checkpoint_model is None:
                checkpoint_model = checkpoint

            # If the classifier head shape does not match (e.g., ImageNet -> CIFAR), remove it so load succeeds.
            # state_dict = model.state_dict()
            # for k in ['head.weight', 'head.bias']:
            #     if k in checkpoint_model and checkpoint_model[k].shape != state_dict.get(k, None).shape:
            #         print(f"Removing key {k} from pretrained checkpoint (shape mismatch: {checkpoint_model[k].shape} vs {state_dict.get(k, None)})")
            #         del checkpoint_model[k]

            utils.load_state_dict(model, checkpoint_model, prefix=args.model_prefix)
            # clear load_weights so downstream code does not attempt to reload
            args.load_weights = ''

    else:
        model = create_model(
            args.model, 
            pretrained=False, 
            num_classes=args.nb_classes, 
            drop_path_rate=args.drop_path,
            layer_scale_init_value=args.layer_scale_init_value,
            head_init_scale=args.head_init_scale,
        )
    if args.model_summary:

        from torchinfo import summary
        summary(model, input_size=(1, 3, 32, 32), device="cpu" if not torch.cuda.is_available() else "cuda")
        # return 0

    if args.eval:
        print(f"Eval only mode")
        test_stats = evaluate(data_loader_val, model, device, use_amp=args.use_amp)
        print(f"Accuracy of the network on {len(dataset_val)} test images: {test_stats['acc1']:.5f}%")
        

    if not(args.finetune):
        return
    else:
        # print("Load ckpt from %s" % args.finetune)
        # if args.finetune.startswith('https'):
        #     checkpoint = torch.hub.load_state_dict_from_url(
        #         args.finetune, map_location='cpu', check_hash=True)
        # else:
        #     checkpoint = torch.load(args.finetune, map_location='cpu')

        # checkpoint_model = None
        # for model_key in args.model_key.split('|'):
        #     if model_key in checkpoint:
        #         checkpoint_model = checkpoint[model_key]
        #         print("Load state_dict by model_key = %s" % model_key)
        #         break
        # if checkpoint_model is None:
        #     checkpoint_model = checkpoint
        # state_dict = model.state_dict()
        # for k in ['head.weight', 'head.bias']:
        #     if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
        #         print(f"Removing key {k} from pretrained checkpoint")
        #         del checkpoint_model[k]
        # utils.load_state_dict(model, checkpoint_model, prefix=args.model_prefix)
        print('Starting FineTuning')
    model.to(device)

    model_ema = None
    if args.model_ema:
        # Important to create EMA model after cuda(), DP wrapper, and AMP but before SyncBN and DDP wrapper
        model_ema = ModelEma(
            model,
            decay=args.model_ema_decay,
            device='cpu' if args.model_ema_force_cpu else '',
            resume='')
        print("Using EMA with decay = %.8f" % args.model_ema_decay)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # print("Model = %s" % str(model_without_ddp))
    print('number of params:', n_parameters)

    total_batch_size = args.batch_size * args.update_freq * utils.get_world_size()
    num_training_steps_per_epoch = len(dataset_train) // total_batch_size
    print("LR = %.8f" % args.lr)
    print("Batch size = %d" % total_batch_size)
    print("Update frequent = %d" % args.update_freq)
    print("Number of training examples = %d" % len(dataset_train))
    print("Number of training training per epoch = %d" % num_training_steps_per_epoch)

    if args.layer_decay < 1.0 or args.layer_decay > 1.0:
        num_layers = 12 # convnext layers divided into 12 parts, each with a different decayed lr value.
        assert args.model in ['convnext_small', 'convnext_base', 'convnext_large', 'convnext_xlarge'], \
             "Layer Decay impl only supports convnext_small/base/large/xlarge"
        assigner = LayerDecayValueAssigner(list(args.layer_decay ** (num_layers + 1 - i) for i in range(num_layers + 2)))
    else:
        assigner = None

    if assigner is not None:
        print("Assigned values = %s" % str(assigner.values))

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
        model_without_ddp = model.module

    optimizer = create_optimizer(
        args, model_without_ddp, skip_list=None,
        get_num_layer=assigner.get_layer_id if assigner is not None else None, 
        get_layer_scale=assigner.get_scale if assigner is not None else None)

    loss_scaler = NativeScaler() # if args.use_amp is False, this won't be used

    print("Use Cosine LR scheduler")
    lr_schedule_values = utils.cosine_scheduler(
        args.lr, args.min_lr, args.epochs, num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs, warmup_steps=args.warmup_steps,
    )

    if args.weight_decay_end is None:
        args.weight_decay_end = args.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        args.weight_decay, args.weight_decay_end, args.epochs, num_training_steps_per_epoch)
    print("Max WD = %.7f, Min WD = %.7f" % (max(wd_schedule_values), min(wd_schedule_values)))

    if mixup_fn is not None and (args.mixup > 0 or args.cutmix > 0):
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()
        
    print(f"Using criterion: {criterion.__class__.__name__}")

    print("criterion = %s" % str(criterion))




    # if args.resume_hossein:
    #     # With this simpler forced loading:
    #     checkpoint_path = os.path.join(args.output_dir, args.resume_hossein)
    #     if os.path.exists(checkpoint_path):
    #         print(f"FORCE LOADING checkpoint from {checkpoint_path}")
    #         checkpoint = torch.load(checkpoint_path, map_location='cpu')
            
    #         # Try different possible keys
    #         if 'model' in checkpoint:
    #             state_dict = checkpoint['model']
    #         elif 'model_state_dict' in checkpoint:
    #             state_dict = checkpoint['model_state_dict']
    #         elif 'state_dict' in checkpoint:
    #             state_dict = checkpoint['state_dict']
    #         else:
    #             state_dict = checkpoint
            
    #         # Remove 'module.' prefix if present
    #         new_state_dict = {}
    #         for k, v in state_dict.items():
    #             name = k[7:] if k.startswith('module.') else k
    #             new_state_dict[name] = v
            
    #         # Load with strict=False
    #         missing, unexpected = model_without_ddp.load_state_dict(new_state_dict, strict=False)
    #         print(f"Loaded checkpoint - Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
            
    #         # Optionally load optimizer state
    #         if 'optimizer' in checkpoint and optimizer is not None:
    #             optimizer.load_state_dict(checkpoint['optimizer'])
    #             print("Loaded optimizer state")
            
    #         if 'epoch' in checkpoint:
    #             args.start_epoch = checkpoint['epoch'] + 1
    #             print(f"Resuming from epoch {args.start_epoch}")
    #     else:
    #         print(f"Checkpoint not found at {checkpoint_path}, starting from scratch")
    #         utils.auto_load_model(args=args, model=model, model_without_ddp=model_without_ddp,
    #                             optimizer=optimizer, loss_scaler=loss_scaler, model_ema=model_ema)
            

    if args.resume_hossein:
        checkpoint_path = os.path.join(args.output_dir, args.resume_hossein)
        if os.path.exists(checkpoint_path):
            print(f"FORCE LOADING checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            
            # Try different possible keys
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Remove 'module.' prefix if present
            new_state_dict = {}
            for k, v in state_dict.items():
                name = k[7:] if k.startswith('module.') else k
                new_state_dict[name] = v
            
            # Load with strict=False
            missing, unexpected = model_without_ddp.load_state_dict(new_state_dict, strict=False)
            print(f"Loaded checkpoint - Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
            
            # ONLY load optimizer if it matches (skip if error)
            if 'optimizer' in checkpoint and optimizer is not None:
                try:
                    optimizer.load_state_dict(checkpoint['optimizer'])
                    print("Loaded optimizer state")
                except ValueError as e:
                    print(f"Skipping optimizer loading (mismatch): {e}")
            
            if 'epoch' in checkpoint:
                args.start_epoch = checkpoint['epoch'] + 1
                print(f"Resuming from epoch {args.start_epoch}")
            
            if 'accuracy' in checkpoint:
                max_accuracy = checkpoint['accuracy']
                print(f"Previous best accuracy: {max_accuracy:.2f}%")
        else:
            print(f"Checkpoint not found at {checkpoint_path}, starting from scratch")
            
  

    print("Start training for %d epochs" % args.epochs)
    hooks = {}
    layer_sparsities = defaultdict(list)
    
    def register_hooks(module, prefix=''):
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            if hasattr(child, 'forward'):
                hook = SparsityHook(full_name, t_max=args.ttfs_tmax)
                child.register_forward_hook(hook)
                hooks[full_name] = hook

    register_hooks(model)
    start_time = time.time()

    # Training loop
    max_accuracy =0 
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        if log_writer is not None:
            log_writer.set_step(epoch * num_training_steps_per_epoch * args.update_freq)
        if wandb_logger:
            wandb_logger.set_steps()

        # Train one epoch
        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer,
            device, epoch, loss_scaler, args.clip_grad, model_ema, mixup_fn,
            log_writer=log_writer, wandb_logger=wandb_logger, start_steps=epoch * num_training_steps_per_epoch,
            lr_schedule_values=lr_schedule_values, wd_schedule_values=wd_schedule_values,
            num_training_steps_per_epoch=num_training_steps_per_epoch, update_freq=args.update_freq,
            use_amp=args.use_amp,
            lambda_delay=args.lambda_delay,
            lambda_sparsity=args.lambda_sparsity
        )

        # Evaluate
        test_stats = None
        if data_loader_val is not None:
            test_stats = evaluate(data_loader_val, model, device, use_amp=args.use_amp)
            print(f"Accuracy of the model: {test_stats['acc1']:.1f}%")
            
            if max_accuracy < test_stats["acc1"]:
                max_accuracy = test_stats["acc1"]
                best_path = os.path.join(args.output_dir, f'checkpoint-{epoch}-acc{test_stats["acc1"]:.2f}.pth')
                torch.save({
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'accuracy': test_stats["acc1"],
                }, best_path)
                print(f"✓ Saved best checkpoint (acc: {test_stats['acc1']:.2f}%)")
            else:
                print(f"  No improvement (current: {test_stats['acc1']:.2f}%, best: {max_accuracy:.2f}%)")
            
            print(f'Max accuracy so far: {max_accuracy:.2f}%')

            if log_writer is not None:
                log_writer.update(test_acc1=test_stats['acc1'], head="perf", step=epoch)
                log_writer.update(test_acc5=test_stats['acc5'], head="perf", step=epoch)
                log_writer.update(test_loss=test_stats['loss'], head="perf", step=epoch)

        # Log stats
        if test_stats is not None:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}
        else:
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

        if args.output_dir and utils.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

        if wandb_logger:
            wandb_logger.log_epoch_metrics(log_stats)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('ConvNeXt training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)