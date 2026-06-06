


# def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                     data_loader: Iterable, optimizer: torch.optim.Optimizer,
#                     device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
#                     model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None, log_writer=None,
#                     wandb_logger=None, start_steps=None, lr_schedule_values=None, wd_schedule_values=None,
#                     num_training_steps_per_epoch=None, update_freq=None, use_amp=False,
#                     lambda_delay: float = 0.1, lambda_spike: float = 0.0):
#     model.train(True)
#     metric_logger = utils.MetricLogger(delimiter="  ")
#     metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
#     metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
#     header = 'Epoch: [{}]'.format(epoch)
#     print_freq = 10

#     optimizer.zero_grad()

#     for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
#         step = data_iter_step // update_freq
#         if step >= num_training_steps_per_epoch:
#             continue
#         it = start_steps + step  # global training iteration
#         # Update LR & WD for the first acc
#         if lr_schedule_values is not None or wd_schedule_values is not None and data_iter_step % update_freq == 0:
#             for i, param_group in enumerate(optimizer.param_groups):
#                 if lr_schedule_values is not None:
#                     param_group["lr"] = lr_schedule_values[it] * param_group["lr_scale"]
#                 if wd_schedule_values is not None and param_group["weight_decay"] > 0:
#                     param_group["weight_decay"] = wd_schedule_values[it]

#         samples = samples.to(device, non_blocking=True)
#         targets = targets.to(device, non_blocking=True)

#         if mixup_fn is not None:
#             samples, targets = mixup_fn(samples, targets)

#         if use_amp:
#             with torch.cuda.amp.autocast():
#                 output = model(samples)
#                 loss_cls  = criterion(output, targets)
#         else: # full precision
#             output = model(samples)
#             loss_cls  = criterion(output, targets)
# # HOSESIN
#         loss_delay = delay_regularization(model)
#         sparsity_reg = spike_regularization(model)  # fractional sparsity across modules

#         # combine losses: delay term encourages larger delays (delay_regularization returns negative reg)
#         # lambda_spike retains its name but is applied to sparsity_reg (penalize firing by encouraging silence)
#         firing_reg = 1.0 - sparsity_reg       
#         # loss = loss_cls + lambda_delay * loss_delay + lambda_spike * firing_reg
#         loss = loss_cls
#         # HOSSEIN
#         loss_value = loss.item()

#         if not math.isfinite(loss_value): # this could trigger if using AMP
#             print("Loss is {}, stopping training".format(loss_value))
#             assert math.isfinite(loss_value)

#         if use_amp:
#             # this attribute is added by timm on one optimizer (adahessian)
#             is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
#             loss /= update_freq
#             grad_norm = loss_scaler(loss, optimizer, clip_grad=max_norm,
#                                     parameters=model.parameters(), create_graph=is_second_order,
#                                     update_grad=(data_iter_step + 1) % update_freq == 0)
#             if (data_iter_step + 1) % update_freq == 0:
#                 optimizer.zero_grad()
#                 if model_ema is not None:
#                     model_ema.update(model)
#         else: # full precision
#             loss /= update_freq
#             loss.backward()
#             if (data_iter_step + 1) % update_freq == 0:
#                 optimizer.step()
#                 optimizer.zero_grad()
#                 if model_ema is not None:
#                     model_ema.update(model)

#         torch.cuda.synchronize()

#         if mixup_fn is None:
#             class_acc = (output.max(-1)[-1] == targets).float().mean()
#         else:
#             class_acc = None
#         metric_logger.update(loss=loss_value)
#         metric_logger.update(class_acc=class_acc)
#         # log regularization scalars so they appear in per-epoch stats
#         try:
#             metric_logger.update(delay_reg=loss_delay.item())
#             metric_logger.update(sparsity_reg=sparsity_reg.item())
#         except Exception:
#             # if they are not scalars or not available, skip
#             pass
#         min_lr = 10.
#         max_lr = 0.
#         for group in optimizer.param_groups:
#             min_lr = min(min_lr, group["lr"])
#             max_lr = max(max_lr, group["lr"])

#         metric_logger.update(lr=max_lr)
#         metric_logger.update(min_lr=min_lr)
#         weight_decay_value = None
#         for group in optimizer.param_groups:
#             if group["weight_decay"] > 0:
#                 weight_decay_value = group["weight_decay"]
#         metric_logger.update(weight_decay=weight_decay_value)
#         if use_amp:
#             metric_logger.update(grad_norm=grad_norm)

#         if log_writer is not None:
#             log_writer.update(loss=loss_value, head="loss")
#             log_writer.update(class_acc=class_acc, head="loss")
#             log_writer.update(lr=max_lr, head="opt")
#             log_writer.update(min_lr=min_lr, head="opt")
#             log_writer.update(weight_decay=weight_decay_value, head="opt")
#             if use_amp:
#                 log_writer.update(grad_norm=grad_norm, head="opt")
#             log_writer.set_step()
#             # log regularization terms
#             log_writer.update(delay_reg=loss_delay.item(), head="loss")
#             log_writer.update(sparsity_reg=sparsity_reg.item(), head="loss")

#         if wandb_logger:
#             wandb_logger._wandb.log({
#                 'Rank-0 Batch Wise/train_loss': loss_value,
#                 'Rank-0 Batch Wise/train_max_lr': max_lr,
#                 'Rank-0 Batch Wise/train_min_lr': min_lr
#             }, commit=False)
#             if class_acc:
#                 wandb_logger._wandb.log({'Rank-0 Batch Wise/train_class_acc': class_acc}, commit=False)
#             if use_amp:
#                 wandb_logger._wandb.log({'Rank-0 Batch Wise/train_grad_norm': grad_norm}, commit=False)
#             # log regularization metrics
#             wandb_logger._wandb.log({'Rank-0 Batch Wise/global_train_step': it,
#                                           'Rank-0 Batch Wise/delay_reg': loss_delay.item(),
#                                           'Rank-0 Batch Wise/sparsity_reg': sparsity_reg.item()}, commit=False)
            

#     # gather the stats from all processes
#     metric_logger.synchronize_between_processes()
#     print("Averaged stats:", metric_logger)
#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

import math
from typing import Iterable, Optional
import torch
from timm.data import Mixup
from timm.utils import accuracy, ModelEma

import utils


def delay_regularization(model, target_delay=0.3):
    """Encourage delays to be around target_delay value"""
    reg = 0.0
    count = 0
    for m in model.modules():
        if hasattr(m, 'D_mid'):
            delays = torch.relu(m.D_mid)
            reg = reg + torch.mean((delays - target_delay) ** 2)
            count += 1
        if hasattr(m, 'D_out'):
            delays = torch.relu(m.D_out)
            reg = reg + torch.mean((delays - target_delay) ** 2)
            count += 1
    return reg / count if count > 0 else torch.tensor(0.0)


def spike_regularization(model, target_sparsity=0.5, eps=1e-6):
    """Compute sparsity (fraction silent) and penalize deviation from target"""
    regs = []
    for m in model.modules():
        if hasattr(m, 'latest_spike') and m.latest_spike is not None:
            ts = m.latest_spike
            tmax = getattr(m, 't_max', 1.0)
            try:
                sparsity = torch.mean((ts >= (tmax - eps)).float())
                # Penalize deviation from target sparsity
                regs.append((sparsity - target_sparsity) ** 2)
            except Exception:
                continue
    if len(regs) == 0:
        return torch.tensor(0.0)
    return torch.stack(regs).mean()


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None, mixup_fn: Optional[Mixup] = None, log_writer=None,
                    wandb_logger=None, start_steps=None, lr_schedule_values=None, wd_schedule_values=None,
                    num_training_steps_per_epoch=None, update_freq=None, use_amp=False,
                    lambda_delay: float = 0.001, lambda_sparsity: float = 0.01, 
                    lambda_spike_firing: float = 0.001):
    
    model.train(True)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    optimizer.zero_grad()

    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        step = data_iter_step // update_freq
        if step >= num_training_steps_per_epoch:
            continue
        it = start_steps + step
        
        # Update LR & WD
        if lr_schedule_values is not None or wd_schedule_values is not None and data_iter_step % update_freq == 0:
            for i, param_group in enumerate(optimizer.param_groups):
                if lr_schedule_values is not None:
                    param_group["lr"] = lr_schedule_values[it] * param_group["lr_scale"]
                if wd_schedule_values is not None and param_group["weight_decay"] > 0:
                    param_group["weight_decay"] = wd_schedule_values[it]

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        if use_amp:
            with torch.cuda.amp.autocast():
                output = model(samples)
                loss_cls = criterion(output, targets)
        else:
            output = model(samples)
            loss_cls = criterion(output, targets)

        # Calculate regularizations
        loss_delay = delay_regularization(model)
        sparsity_loss = spike_regularization(model, target_sparsity=0.5)
        
        # COMBINE LOSSES - UNCOMMENTED AND FIXED!
        loss = loss_cls
        # + lambda_delay * loss_delay + lambda_sparsity * sparsity_loss
        
        loss_value = loss.item()

        # Debug logging for first few steps
        if data_iter_step < 5:
            with torch.no_grad():
                if mixup_fn is None:
                    pred = output.argmax(1)
                    acc = (pred == targets).float().mean()
                    print(f"  [Debug] Batch acc: {acc:.3f}, loss_cls: {loss_cls:.4f}, loss_delay: {loss_delay:.4f}, sparsity_loss: {sparsity_loss:.4f}")
                    print(f"  [Debug] Logit range: [{output.min():.3f}, {output.max():.3f}], std: {output.std():.3f}")

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            assert math.isfinite(loss_value)

        if use_amp:
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss /= update_freq
            grad_norm = loss_scaler(loss, optimizer, clip_grad=max_norm,
                                    parameters=model.parameters(), create_graph=is_second_order,
                                    update_grad=(data_iter_step + 1) % update_freq == 0)
            if (data_iter_step + 1) % update_freq == 0:
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)
        else:
            loss /= update_freq
            loss.backward()
            
            # Gradient clipping
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            
            if (data_iter_step + 1) % update_freq == 0:
                optimizer.step()
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)

        torch.cuda.synchronize()

        if mixup_fn is None:
            class_acc = (output.max(-1)[-1] == targets).float().mean()
        else:
            class_acc = None
            
        metric_logger.update(loss=loss_value)
        metric_logger.update(class_acc=class_acc)
        metric_logger.update(delay_reg=loss_delay.item() if torch.is_tensor(loss_delay) else loss_delay)
        metric_logger.update(sparsity_reg=sparsity_loss.item() if torch.is_tensor(sparsity_loss) else sparsity_loss)
        
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)
        metric_logger.update(min_lr=min_lr)
        weight_decay_value = None
        for group in optimizer.param_groups:
            if group["weight_decay"] > 0:
                weight_decay_value = group["weight_decay"]
        metric_logger.update(weight_decay=weight_decay_value)
        
        if use_amp:
            metric_logger.update(grad_norm=grad_norm)

        if log_writer is not None:
            log_writer.update(loss=loss_value, head="loss")
            log_writer.update(class_acc=class_acc, head="loss")
            log_writer.update(lr=max_lr, head="opt")
            log_writer.update(min_lr=min_lr, head="opt")
            log_writer.update(weight_decay=weight_decay_value, head="opt")
            log_writer.update(delay_reg=loss_delay.item() if torch.is_tensor(loss_delay) else loss_delay, head="loss")
            log_writer.update(sparsity_reg=sparsity_loss.item() if torch.is_tensor(sparsity_loss) else sparsity_loss, head="loss")
            if use_amp:
                log_writer.update(grad_norm=grad_norm, head="opt")
            log_writer.set_step()

        if wandb_logger:
            wandb_logger._wandb.log({
                'Rank-0 Batch Wise/train_loss': loss_value,
                'Rank-0 Batch Wise/train_max_lr': max_lr,
                'Rank-0 Batch Wise/train_min_lr': min_lr,
                'Rank-0 Batch Wise/delay_reg': loss_delay.item() if torch.is_tensor(loss_delay) else loss_delay,
                'Rank-0 Batch Wise/sparsity_reg': sparsity_loss.item() if torch.is_tensor(sparsity_loss) else sparsity_loss,
            }, commit=False)
            if class_acc:
                wandb_logger._wandb.log({'Rank-0 Batch Wise/train_class_acc': class_acc}, commit=False)
            if use_amp:
                wandb_logger._wandb.log({'Rank-0 Batch Wise/train_grad_norm': grad_norm}, commit=False)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, use_amp=False):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    # switch to evaluation mode
    model.eval()
    for batch in metric_logger.log_every(data_loader, 10, header):
        images = batch[0]
        target = batch[-1]

        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # compute output
        if use_amp:
            with torch.cuda.amp.autocast():
                output = model(images)
                loss = criterion(output, target)
        else:
            output = model(images)
            loss = criterion(output, target)

        acc1, acc5 = accuracy(output, target, topk=(1, 5))

        batch_size = images.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
    
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}