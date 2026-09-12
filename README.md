# Spiking ConvNeXt Experiments

This repository contains experiments on adapting ConvNeXt-style image classifiers to spiking computation. The main focus is on initializing spiking models from trained artificial neural networks and studying temporal and sparsity-related regularization during subsequent SNN training.

## Experimental Workflow

A typical workflow consists of:

1. training or loading an ANN ConvNeXt checkpoint;
2. initializing the corresponding spiking model from ANN weights;
3. training the spiking network with temporal and sparsity regularization;
4. evaluating accuracy together with spike-related behavior.

The training interface exposes parameters such as `lambda_delay` and `lambda_sparsity`, as well as standard optimization, mixed-precision, and checkpoint-resume options.

## Example

```bash
python main_32_32.py \
  --spiking True \
  --pretrained_ann ./ann_checkpoints/ann_best.pth \
  --lr 1e-4 \
  --batch_size 256 \
  --lambda_delay 0.001 \
  --lambda_sparsity 0.02 \
  --output_dir ./snn_from_ann/
```

## Repository Notes

This codebase is built on ConvNeXt implementation material derived from the original Meta/Facebook Research ConvNeXt project. Files such as the original installation and ImageNet training documentation are retained as upstream references, while the spiking/TTFS experiment code in this repository extends the baseline for the experiments described above.

## Upstream Attribution

ConvNeXt was introduced by Liu et al. in *A ConvNet for the 2020s*. The original implementation is available at:

https://github.com/facebookresearch/ConvNeXt

This repository should be considered an experimental derivative rather than an original implementation of the ConvNeXt backbone.
