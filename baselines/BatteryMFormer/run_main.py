import argparse
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
import json
import random
import pickle
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error
from accelerate import (
    Accelerator,
    DataLoaderConfiguration,
    DistributedDataParallelKwargs,
    DeepSpeedPlugin,
    load_checkpoint_in_model,
)
from accelerate.utils import set_seed as accelerate_set_seed
from data_provider.data_factory import data_provider_soh, preserve_legacy_dataloader_rng
from utils.tools import EarlyStopping
from utils.streaming_metrics import (
    add_masked_metric_statistics_,
    masked_metric_batch_statistics,
    metrics_from_statistics,
    new_metric_totals,
)
import joblib
from models import PatchTST, iTransformer, DLinear, CPTransformer, CPTransformerFM, CPMLP, BatteryMFormer
from models import TimeMixerPP, IC2ML, PatchMLP
from models import ConvTimeNet
from models import TimeBridge
from src.models import degradation_queryformer
from src.models import pdet_batterymformer
from src.models import pdet_batterymformer_v2
from src.models import hdhformer
from src.models import hierarchical_multiscale_batterymformer
from src.models import hyper_degradation_batterymformer
from src.models import prefix_trajectory_consistency
from src.models import shape_prefix_consistency
from src.models import long_prefix_consistency
from src.models import raw_shape_adapted_batterymformer
from src.models import pretrained_prefix_trajectory_batterymformer
from src.models import encoder_pretrained_hyper_batterymformer
import warnings
import wandb
from pathlib import Path
from safetensors.torch import load_file as load_safetensors

warnings.filterwarnings('ignore')

if not hasattr(wandb, "init"):
    class _NullWandbRun:
        def __init__(self):
            self.summary = {}

    class _NullWandb:
        def __init__(self):
            self.run = None

        def init(self, **kwargs):
            self.run = _NullWandbRun()
            return self.run

        def log(self, *args, **kwargs):
            return None

        def finish(self):
            self.run = None

    wandb = _NullWandb()

def parse_wandb_tags(tags):
    """Parse a comma-separated tag string into a clean list."""
    if not tags:
        return None
    if isinstance(tags, (list, tuple)):
        cleaned = [str(tag).strip() for tag in tags if str(tag).strip()]
        return cleaned or None
    cleaned = [tag.strip() for tag in str(tags).split(',') if tag.strip()]
    return cleaned or None

def print_detailed_parameters(model, accelerator):
    total_params = 0
    trainable_params = 0
    

    accelerator.print(f"{'Parameter':<50} {'Shape':<25} {'Size':<10} {'Trainable':<10}")
    accelerator.print("-" * 100)
    
    for name, param in model.named_parameters():
        param_size = param.numel()
        param_shape = list(param.shape)
        
        total_params += param_size
        if param.requires_grad:
            trainable_params += param_size
        
        accelerator.print(f"{name:<50} {str(param_shape):<25} {param_size:<10,} {param.requires_grad:<10}")
    
    accelerator.print("-" * 100)
    accelerator.print(f"\nTotal parameters: {total_params:,}")
    accelerator.print(f"Trainable parameters: {trainable_params:,}")
    accelerator.print(f"Percentage of trainable parameters: {100 * trainable_params/total_params:.2f}%")

def set_seed(seed):
    """Set random seed for reproducibility"""
    accelerate_set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_model(args):
    """Get model based on model name"""
    model_dict = {
        'PatchTST': PatchTST,
        'iTransformer': iTransformer,
        'DLinear': DLinear,
        'CPTransformer': CPTransformer,
        'CPTransformer-FM': CPTransformerFM,
        'CPMLP': CPMLP,
        'TimeMixerPP': TimeMixerPP,
        'PatchMLP': PatchMLP,
        'BatteryMFormer': BatteryMFormer,
        'IC2ML': IC2ML,
        'ConvTimeNet': ConvTimeNet,
        'TimeBridge': TimeBridge,
        'DegradationQueryFormer': degradation_queryformer,
        'PDETFormer': pdet_batterymformer,
        'PDETFormerV2': pdet_batterymformer_v2,
        'HDHFormer': hdhformer,
        'HMSBatteryMFormer': hierarchical_multiscale_batterymformer,
        'HyperDegradationBatteryMFormer': hyper_degradation_batterymformer,
        'PrefixTrajectoryConsistentBatteryMFormer': prefix_trajectory_consistency,
        'ShapePrefixConsistentBatteryMFormer': shape_prefix_consistency,
        'LongPrefixConsistentBatteryMFormer': long_prefix_consistency,
        'RawShapeAdaptedBatteryMFormer': raw_shape_adapted_batterymformer,
        'PretrainedPrefixTrajectoryBatteryMFormer': pretrained_prefix_trajectory_batterymformer,
        'EncoderPretrainedHyperBatteryMFormer': encoder_pretrained_hyper_batterymformer,
    }

    if args.model not in model_dict:
        raise ValueError(f"Model {args.model} not supported")

    model = model_dict[args.model].Model(args)
    return model


def maybe_resume_model(model, args, accelerator):
    """
    If requested, load existing model weights from args.checkpoints/model.safetensors
    before continuing training.
    """
    if not getattr(args, "resume_existing", False):
        return False

    ckpt_dir = Path(args.checkpoints)
    state_path = ckpt_dir / "model.safetensors"
    if not state_path.exists():
        accelerator.print(f"[resume_existing] No model.safetensors found in {ckpt_dir}, starting from scratch.")
        return False

    load_checkpoint_in_model(model, str(ckpt_dir))
    accelerator.print(f"[resume_existing] Loaded existing weights from {state_path}")
    return True


def maybe_initialize_hms_model(model, args, accelerator):
    checkpoint = getattr(args, 'hms_init_checkpoint', '')
    if args.model != 'HMSBatteryMFormer' or not checkpoint:
        return False
    state = load_safetensors(checkpoint, device='cpu')
    incompatibility = model.load_state_dict(state, strict=False)
    unexpected = list(incompatibility.unexpected_keys)
    missing = list(incompatibility.missing_keys)
    allowed_prefixes = (
        'soc_patch_encoder.multiscale.',
        'soc_patch_encoder.residual_fusion.',
        'soc_patch_encoder.residual_gate.',
        'hms_trajectory_head.',
    )
    invalid_missing = [key for key in missing if not key.startswith(allowed_prefixes)]
    if unexpected or invalid_missing:
        raise RuntimeError(
            f'Incompatible HMS initialization: unexpected={unexpected[:5]}, '
            f'invalid_missing={invalid_missing[:5]}'
        )
    accelerator.print(
        f'[HMS init] Loaded {len(state)} released BatteryMFormer tensors; '
        f'{len(missing)} adapter tensors retain identity-safe initialization.'
    )
    return True


def maybe_initialize_hyper_model(model, args, accelerator):
    checkpoint = getattr(args, 'hyper_init_checkpoint', '')
    if args.model not in {
        'HyperDegradationBatteryMFormer',
        'PrefixTrajectoryConsistentBatteryMFormer',
        'ShapePrefixConsistentBatteryMFormer',
        'LongPrefixConsistentBatteryMFormer',
        'RawShapeAdaptedBatteryMFormer',
        'PretrainedPrefixTrajectoryBatteryMFormer',
        'EncoderPretrainedHyperBatteryMFormer',
    } or not checkpoint:
        return False
    state = load_safetensors(checkpoint, device='cpu')
    incompatibility = model.load_state_dict(state, strict=False)
    unexpected = list(incompatibility.unexpected_keys)
    missing = list(incompatibility.missing_keys)
    allowed_prefix = 'output_extrapolation.'
    allowed_names = {
        'output_extrapolation.latent_norm.weight',
        'output_extrapolation.latent_norm.bias',
        'output_extrapolation.adapter_gate',
        'output_extrapolation.down',
        'output_extrapolation.up',
    }
    invalid_missing = [
        key for key in missing
        if not (
            (key.startswith(allowed_prefix) and (
                key in allowed_names
                or '.condition_encoder.' in key
                or '.prefix_encoder.' in key
                or '.router.' in key
                or '.shape_head.' in key
                or '.shape_feedback.' in key
                or '.raw_encoder.' in key
                or '.trajectory_branch.' in key
                or key == 'output_extrapolation.shape_gate'
                or key == 'output_extrapolation.trajectory_gate'
            ))
            or key.startswith('shape_teacher.')
            or key in {'spc_shape_mean', 'spc_shape_std'}
        )
    ]
    if unexpected or invalid_missing:
        raise RuntimeError(
            f'Incompatible hyper initialization: unexpected={unexpected[:5]}, '
            f'invalid_missing={invalid_missing[:5]}'
        )
    accelerator.print(
        f'[Hyper init] Loaded {len(state)} BatteryMFormer tensors; '
        f'{len(missing)} adapter tensors retain identity initialization.'
    )
    return True


def maybe_initialize_encoder_pretraining(model, args, accelerator):
    checkpoint = getattr(args, 'encoder_pretrain_checkpoint', '')
    if args.model != 'EncoderPretrainedHyperBatteryMFormer' or not checkpoint:
        return False
    model.load_pretrained_encoder(checkpoint, args.encoder_pretrain_strength)
    accelerator.print(
        f'[Encoder pretrain] Loaded native BMF encoder weights from {checkpoint} '
        f'at strength {args.encoder_pretrain_strength:.3f}.'
    )
    return True


def masked_mse_loss(pred, target, mask):
    """
    Calculate MSE loss only on valid positions (from cycle 101 to EOL)
    """
    # Only calculate loss on valid positions
    valid_pred = pred * mask
    valid_target = target * mask

    # Calculate squared error
    squared_error = (valid_pred - valid_target) ** 2

    # Average over valid positions only
    loss = squared_error.sum() / mask.sum()

    return loss


def anchor_coordinate_tensors(outputs, target, trajectory_mask, soh_input,
                              curve_attn_mask, args):
    """Return training target and metric-space prediction for anchor runs.

    The formal anchor protocol changes only the prediction coordinate.  The
    model predicts ``SOH_future - SOH_last_visible`` in the same normalized
    coordinates used by the native loader.  Metrics and exported arrays are
    always reconstructed in the original absolute normalized coordinate.
    ``curve_attn_mask`` identifies the last visible prefix for every sample;
    this is necessary because the formal loader contains prefixes 1..100.
    """
    if getattr(args, "target_coordinate", "absolute") != "anchor":
        return target, outputs, None
    if soh_input is None:
        raise RuntimeError("Anchor coordinate requires soh_input")
    if curve_attn_mask is not None:
        visible = curve_attn_mask.to(dtype=torch.long).sum(dim=1).clamp_min(1) - 1
    else:
        visible = (soh_input.abs().sum(dim=-1) > 0).to(dtype=torch.long).sum(dim=1).clamp_min(1) - 1
    visible = visible.to(device=soh_input.device)
    anchor = soh_input[:, :, 0].gather(1, visible.unsqueeze(1)).squeeze(1)
    anchor_column = anchor.unsqueeze(1).to(dtype=outputs.dtype)
    residual_target = target - anchor_column
    absolute_output = outputs + anchor_column
    return residual_target, absolute_output, anchor


def get_eol_threshold_for_dataset(dataset_name):
    """Get EOL threshold based on dataset name. CALB uses 0.9, others use 0.8."""
    return 0.9 if dataset_name == 'CALB' else 0.8


def calculate_masked_metrics(pred, target, mask, eol_threshold=0.8):
    """
    Calculate MAPE, RMSE, MAE on masked regions

    Args:
        pred: predicted SOH values (normalized)
        target: target SOH values (normalized)
        mask: mask array
        eol_threshold: EOL threshold used for normalization (0.8 for most, 0.9 for CALB)
    """
    # Convert to numpy if needed
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()

    # Reverse normalization to real SOH values
    # Normalization was: (soh - eol_threshold) / (1.0 - eol_threshold)
    # So reverse is: soh = pred * (1.0 - eol_threshold) + eol_threshold
    pred_real = pred * (1.0 - eol_threshold) + eol_threshold
    target_real = target * (1.0 - eol_threshold) + eol_threshold

    # Get valid positions
    valid_mask = mask > 0
    if valid_mask.sum() == 0:
        return 0.0, 0.0, 0.0

    valid_pred = pred_real[valid_mask]
    valid_target = target_real[valid_mask]

    # Calculate metrics on real SOH values
    mae = np.abs(valid_pred - valid_target).mean()
    mse = ((valid_pred - valid_target) ** 2).mean()
    rmse = np.sqrt(mse)

    # MAPE (only for targets > 0.01 to avoid division by zero)
    valid_for_mape = valid_target > 0.01
    if valid_for_mape.sum() > 0:
        mape = np.abs((valid_target[valid_for_mape] - valid_pred[valid_for_mape]) / valid_target[valid_for_mape]).mean() * 100
    else:
        mape = 0.0

    return mape, rmse, mae


def vali_model(loader, model, criterion, accelerator, args, print_progress=False):
    """
    Encapsulated validation/test function.
    Returns: avg_loss, mape, mae, rmse
    """
    model.eval()
    total_loss = torch.zeros((), dtype=torch.float64, device=accelerator.device)
    count = 0
    metric_totals = new_metric_totals(accelerator.device)
    eol_threshold = get_eol_threshold_for_dataset(args.dataset)

    preserve_legacy_dataloader_rng(loader)
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            cycle_curve_data, curve_attn_mask, soh_input, soh_trajectory, trajectory_mask, aging_condition_embedding, soc_curves, cycle_level_features, life_labels, file_names = batch
            model_target, metric_output_placeholder, _ = anchor_coordinate_tensors(
                torch.zeros_like(soh_trajectory), soh_trajectory, trajectory_mask,
                soh_input, curve_attn_mask, args
            )

            if args.input_mode == 'current_voltage':
                model_kwargs = {'file_names': file_names} if args.model == 'HDHFormer' else {}
                outputs = model(cycle_curve_data=cycle_curve_data, curve_attn_mask=curve_attn_mask, aging_condition_embedding=aging_condition_embedding, soh_trajectory=model_target, trajectory_mask=trajectory_mask, soc_input=soc_curves, soh_input=soh_input, cycle_level_features=cycle_level_features, **model_kwargs)
            elif args.input_mode == 'capacity_increment':
                soh, outputs, RUL = model(capacity_increment=cycle_curve_data, capacity_mask=curve_attn_mask)
            else:
                outputs = model(soh_input=soh_input)

            loss_target, metric_output, _ = anchor_coordinate_tensors(
                outputs, soh_trajectory, trajectory_mask, soh_input,
                curve_attn_mask, args
            )
            loss = criterion(outputs, loss_target, trajectory_mask)
            total_loss += loss.detach().to(dtype=torch.float64)
            count += 1

            batch_statistics = masked_metric_batch_statistics(
                metric_output, soh_trajectory, trajectory_mask, eol_threshold
            )
            if accelerator.num_processes > 1:
                # Gather five values per sample instead of three full 5000-step
                # trajectories. gather_for_metrics still removes padded samples.
                batch_statistics = accelerator.gather_for_metrics(batch_statistics)
            add_masked_metric_statistics_(metric_totals, batch_statistics)

            if print_progress and (batch_idx + 1) % 10 == 0:
                accelerator.print(f'  Processed {batch_idx + 1}/{len(loader)} batches')

    accelerator.wait_for_everyone()
    mape, rmse, mae = metrics_from_statistics(metric_totals)
    avg_loss = float((total_loss / max(count, 1)).item())
    return avg_loss, mape, mae, rmse


def evaluate_detailed(loader, model, criterion, accelerator, args, output_dir):
    """Evaluate once after checkpoint selection and export auditable metrics."""
    if accelerator.num_processes != 1:
        raise RuntimeError("Detailed prediction export currently requires one process.")

    model.eval()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    evaluation_started = time.perf_counter()
    sample_rows = []
    cell_accumulators = {}
    context_counter = {}
    all_preds = []
    all_targets = []
    all_masks = []
    total_loss = 0.0
    batch_count = 0
    eol_threshold = get_eol_threshold_for_dataset(args.dataset)

    preserve_legacy_dataloader_rng(loader)
    with torch.no_grad():
        for batch in loader:
            cycle_curve_data, curve_attn_mask, soh_input, soh_trajectory, trajectory_mask, aging_condition_embedding, soc_curves, cycle_level_features, life_labels, file_names = batch
            model_target, _, _ = anchor_coordinate_tensors(
                torch.zeros_like(soh_trajectory), soh_trajectory, trajectory_mask,
                soh_input, curve_attn_mask, args
            )
            if args.input_mode == 'current_voltage':
                model_kwargs = {'file_names': file_names} if args.model == 'HDHFormer' else {}
                outputs = model(
                    cycle_curve_data=cycle_curve_data,
                    curve_attn_mask=curve_attn_mask,
                    aging_condition_embedding=aging_condition_embedding,
                    soh_trajectory=model_target,
                    trajectory_mask=trajectory_mask,
                    soc_input=soc_curves,
                    soh_input=soh_input,
                    cycle_level_features=cycle_level_features,
                    **model_kwargs,
                )
            elif args.input_mode == 'capacity_increment':
                _, outputs, _ = model(capacity_increment=cycle_curve_data, capacity_mask=curve_attn_mask)
            else:
                outputs = model(soh_input=soh_input)

            loss_target, metric_output, _ = anchor_coordinate_tensors(
                outputs, soh_trajectory, trajectory_mask, soh_input,
                curve_attn_mask, args
            )
            total_loss += float(criterion(outputs, loss_target, trajectory_mask).item())
            batch_count += 1
            pred = metric_output.detach().cpu().numpy()
            target = soh_trajectory.detach().cpu().numpy()
            mask = trajectory_mask.detach().cpu().numpy()
            all_preds.append(pred)
            all_targets.append(target)
            all_masks.append(mask)

            pred_real = pred * (1.0 - eol_threshold) + eol_threshold
            target_real = target * (1.0 - eol_threshold) + eol_threshold
            for row_index, file_name in enumerate(file_names):
                file_name = str(file_name)
                context = context_counter.get(file_name, 0) + 1
                context_counter[file_name] = context
                valid = mask[row_index] > 0
                errors = pred_real[row_index, valid] - target_real[row_index, valid]
                valid_targets = target_real[row_index, valid]
                ape_valid = valid_targets > 0.01
                abs_sum = float(np.abs(errors).sum())
                sq_sum = float(np.square(errors).sum())
                ape_sum = float((np.abs(errors[ape_valid]) / valid_targets[ape_valid]).sum())
                count = int(valid.sum())
                ape_count = int(ape_valid.sum())
                sample_rows.append({
                    'file_name': file_name,
                    'context_cycles': context,
                    'valid_points': count,
                    'mape_percent': 100.0 * ape_sum / max(ape_count, 1),
                    'mae': abs_sum / max(count, 1),
                    'rmse': np.sqrt(sq_sum / max(count, 1)),
                })
                accumulator = cell_accumulators.setdefault(file_name, {
                    'valid_points': 0, 'ape_points': 0, 'abs_sum': 0.0,
                    'sq_sum': 0.0, 'ape_sum': 0.0, 'contexts': 0,
                })
                accumulator['valid_points'] += count
                accumulator['ape_points'] += ape_count
                accumulator['abs_sum'] += abs_sum
                accumulator['sq_sum'] += sq_sum
                accumulator['ape_sum'] += ape_sum
                accumulator['contexts'] += 1

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - evaluation_started
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    masks = np.concatenate(all_masks, axis=0)
    mape, rmse, mae = calculate_masked_metrics(preds, targets, masks, eol_threshold)
    cell_rows = []
    for file_name, values in sorted(cell_accumulators.items()):
        cell_rows.append({
            'file_name': file_name,
            'contexts': values['contexts'],
            'valid_points': values['valid_points'],
            'mape_percent': 100.0 * values['ape_sum'] / max(values['ape_points'], 1),
            'mae': values['abs_sum'] / max(values['valid_points'], 1),
            'rmse': np.sqrt(values['sq_sum'] / max(values['valid_points'], 1)),
        })

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (output_dir / 'per_sample.csv', sample_rows),
        (output_dir / 'per_cell.csv', cell_rows),
    ):
        with path.open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        'loss': total_loss / max(batch_count, 1),
        'mape_percent': float(mape),
        'mae': float(mae),
        'rmse': float(rmse),
        'sample_count': len(sample_rows),
        'battery_count': len(cell_rows),
        'inference_seconds': inference_seconds,
        'inference_ms_per_prefix': 1000.0 * inference_seconds / max(len(sample_rows), 1),
        'test_access': (
            'not_accessed_selection_only'
            if getattr(args, 'validation_only', False)
            else 'once_after_best_validation_checkpoint_selection'
        ),
    }
    (output_dir / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if getattr(args, 'export_prediction_arrays', False):
        np.savez_compressed(
            output_dir / 'prediction_arrays.npz',
            prediction_normalized=preds.astype(np.float32),
            target_normalized=targets.astype(np.float32),
            mask=masks.astype(np.uint8),
            file_name=np.asarray([row['file_name'] for row in sample_rows]),
            context_cycles=np.asarray([row['context_cycles'] for row in sample_rows], dtype=np.int16),
        )
    return summary


def train(model, train_loader, val_loader, test_loader, optimizer, criterion, accelerator, args, scheduler=None):
    """Train with optional sealed test data during model selection."""
    best_val_loss = float('inf')
    
    # History containers
    train_losses = []
    val_losses = []
    test_losses = []
    test_metrics_history = {'mape': [], 'rmse': [], 'mae': []}
    
    # Track best validation MAPE and corresponding metrics
    best_val_mape = float('inf')
    best_epoch_info = {
        'epoch': 0,
        'test_mape': 0.0,
        'test_mae': 0.0,
        'test_rmse': 0.0,
        'val_mape': float('inf'),
        'val_mae': 0.0,
        'val_rmse': 0.0
    }
    
    # Track final epoch training metrics
    final_train_metrics = {
        'avg_train_loss': 0.0,
        'train_mape': 0.0,
        'train_mae': 0.0,
        'train_rmse': 0.0
    }
    
    checkpoint_path = args.checkpoints
    early_stopping = EarlyStopping(args, accelerator=accelerator, patience=args.patience, least_epochs=1)

    if args.model in {
        'PDETFormer', 'PDETFormerV2', 'HDHFormer',
        'HyperDegradationBatteryMFormer',
        'PrefixTrajectoryConsistentBatteryMFormer',
        'ShapePrefixConsistentBatteryMFormer',
        'LongPrefixConsistentBatteryMFormer',
        'RawShapeAdaptedBatteryMFormer',
    }:
        base_val_loss, base_val_mape, base_val_mae, base_val_rmse = vali_model(
            val_loader, model, criterion, accelerator, args
        )
        if args.seal_test_during_training:
            base_test_loss = base_test_mape = base_test_mae = base_test_rmse = float('nan')
        else:
            base_test_loss, base_test_mape, base_test_mae, base_test_rmse = vali_model(
                test_loader, model, criterion, accelerator, args
            )
        best_val_mape = base_val_mape
        best_epoch_info.update({
            'epoch': 0,
            'test_mape': base_test_mape,
            'test_mae': base_test_mae,
            'test_rmse': base_test_rmse,
            'val_mape': base_val_mape,
            'val_mae': base_val_mae,
            'val_rmse': base_val_rmse,
        })
        early_stopping(
            0,
            base_val_mape,
            base_val_mae,
            base_test_mae,
            model,
            checkpoint_path,
        )
        accelerator.print(f'{args.model} epoch-0 inherited control:')
        if args.seal_test_during_training:
            accelerator.print(f'  Val MAPE: {base_val_mape:.4f}%, Test: sealed')
        else:
            accelerator.print(
                f'  Val MAPE: {base_val_mape:.4f}%, Test MAPE: {base_test_mape:.4f}%'
            )
        del base_val_loss, base_test_loss
    
    for epoch in range(args.train_epochs):
        # ===========================
        # 1. Training Phase
        # ===========================
        model.train()
        train_loss = torch.zeros((), dtype=torch.float64, device=accelerator.device)
        train_count = 0
        train_metric_totals = new_metric_totals(accelerator.device)
        eol_threshold = get_eol_threshold_for_dataset(args.dataset)

        preserve_legacy_dataloader_rng(train_loader)
        for batch_idx, batch in enumerate(train_loader):
            cycle_curve_data, curve_attn_mask, soh_input, soh_trajectory, trajectory_mask, aging_condition_embedding, soc_curves, cycle_level_features, life_labels, file_names = batch[:10]
            model_target, _, _ = anchor_coordinate_tensors(
                torch.zeros_like(soh_trajectory), soh_trajectory, trajectory_mask,
                soh_input, curve_attn_mask, args
            )
            long_prefix_kwargs = {}
            if len(batch) > 10:
                teacher_curves, teacher_mask, teacher_soc, teacher_soh, teacher_features = batch[10:]
                long_prefix_kwargs = {
                    'teacher_cycle_curve_data': teacher_curves,
                    'teacher_curve_attn_mask': teacher_mask,
                    'teacher_soc_input': teacher_soc,
                    'teacher_soh_input': teacher_soh,
                    'teacher_cycle_level_features': teacher_features,
                }

            with accelerator.accumulate(model):
                if args.input_mode == 'current_voltage':
                    model_kwargs = {'file_names': file_names} if args.model == 'HDHFormer' else {}
                    outputs, recovery_loss, life_pred_loss, embedding_alignment_loss, aug_loss = model(cycle_curve_data=cycle_curve_data, curve_attn_mask=curve_attn_mask, aging_condition_embedding=aging_condition_embedding, soh_trajectory=model_target, trajectory_mask=trajectory_mask, soc_input=soc_curves, soh_input=soh_input, cycle_level_features=cycle_level_features, life_labels=life_labels, **model_kwargs, **long_prefix_kwargs)
                elif args.input_mode == 'capacity_increment':
                    soh, outputs, RUL = model(capacity_increment=cycle_curve_data, capacity_mask=curve_attn_mask)
                else:
                    outputs, recovery_loss, life_pred_loss, embedding_alignment_loss, aug_loss = model(soh_input=soh_input)

                if args.model in {'BatteryMFormer', 'HMSBatteryMFormer', 'HyperDegradationBatteryMFormer'}:
                    loss = criterion(outputs, model_target, trajectory_mask) + args.lambda_recovery * recovery_loss + args.lambda_mem * embedding_alignment_loss
                elif args.model in {'PrefixTrajectoryConsistentBatteryMFormer', 'ShapePrefixConsistentBatteryMFormer', 'LongPrefixConsistentBatteryMFormer', 'RawShapeAdaptedBatteryMFormer'}:
                    loss = (
                        criterion(outputs, model_target, trajectory_mask)
                        + args.lambda_prefix_latent * recovery_loss
                        + args.lambda_prefix_relation * life_pred_loss
                    )
                elif args.model == 'PDETFormer':
                    loss = (
                        criterion(outputs, model_target, trajectory_mask)
                        + args.lambda_shape * recovery_loss
                        + args.lambda_eol * life_pred_loss
                        + args.lambda_event * embedding_alignment_loss
                        + args.lambda_residual * aug_loss
                    )
                elif args.model == 'PDETFormerV2':
                    loss = (
                        criterion(outputs, model_target, trajectory_mask)
                        + args.lambda_coefficient * recovery_loss
                        + args.lambda_reliability * life_pred_loss
                        + args.lambda_projection * embedding_alignment_loss
                        + args.lambda_residual * aug_loss
                    )
                elif args.model == 'HDHFormer':
                    loss = (
                        criterion(outputs, model_target, trajectory_mask)
                        + args.lambda_hdh_correction * recovery_loss
                        + args.lambda_hdh_event * life_pred_loss
                        + args.lambda_hdh_smoothness * embedding_alignment_loss
                        + args.lambda_hdh_magnitude * aug_loss
                    )
                else:
                    loss = criterion(outputs, model_target, trajectory_mask)
                accelerator.backward(loss)

                # AcceleratedOptimizer skips intermediate step/zero_grad calls
                # until the configured accumulation boundary is reached.
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.detach().to(dtype=torch.float64)
            train_count += 1

            _, metric_output, _ = anchor_coordinate_tensors(
                outputs, soh_trajectory, trajectory_mask, soh_input,
                curve_attn_mask, args
            )
            batch_statistics = masked_metric_batch_statistics(
                metric_output, soh_trajectory, trajectory_mask, eol_threshold
            )
            if accelerator.num_processes > 1:
                batch_statistics = accelerator.gather_for_metrics(batch_statistics)
            add_masked_metric_statistics_(train_metric_totals, batch_statistics)

            # Print progress occasionally
            print_freq = 1 if len(train_loader) < 10 else 100
            if batch_idx % print_freq == 0:
                if args.model in {'BatteryMFormer', 'HMSBatteryMFormer', 'HyperDegradationBatteryMFormer'}:
                    accelerator.print(f'Epoch {epoch+1}/{args.train_epochs}, Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.6f}, Embedding Alignment Loss: {embedding_alignment_loss.item():.6f}, Recovery Loss: {recovery_loss.item():.6f}')
                elif args.model in {'PrefixTrajectoryConsistentBatteryMFormer', 'ShapePrefixConsistentBatteryMFormer', 'LongPrefixConsistentBatteryMFormer', 'RawShapeAdaptedBatteryMFormer'}:
                    accelerator.print(
                        f'Epoch {epoch+1}/{args.train_epochs}, Batch {batch_idx+1}/{len(train_loader)}, '
                        f'Loss: {loss.item():.6f}, Prefix Latent Loss: {recovery_loss.item():.6f}, '
                        f'Relational Loss: {life_pred_loss.item():.6f}'
                    )
                elif args.model == 'PDETFormer':
                    accelerator.print(
                        f'Epoch {epoch+1}/{args.train_epochs}, Batch {batch_idx+1}/{len(train_loader)}, '
                        f'Loss: {loss.item():.6f}, Shape Loss: {recovery_loss.item():.6f}, '
                        f'Event Loss: {embedding_alignment_loss.item():.6f}, EOL Loss: {life_pred_loss.item():.6f}'
                    )
                elif args.model == 'PDETFormerV2':
                    accelerator.print(
                        f'Epoch {epoch+1}/{args.train_epochs}, Batch {batch_idx+1}/{len(train_loader)}, '
                        f'Loss: {loss.item():.6f}, Coefficient Loss: {recovery_loss.item():.6f}, '
                        f'Reliability Loss: {life_pred_loss.item():.6f}, '
                        f'Projection Loss: {embedding_alignment_loss.item():.6f}'
                    )
                elif args.model == 'HDHFormer':
                    accelerator.print(
                        f'Epoch {epoch+1}/{args.train_epochs}, Batch {batch_idx+1}/{len(train_loader)}, '
                        f'Loss: {loss.item():.6f}, Correction Loss: {recovery_loss.item():.6f}, '
                        f'Event Loss: {life_pred_loss.item():.6f}, '
                        f'Smoothness Loss: {embedding_alignment_loss.item():.6f}'
                    )
                else:
                    accelerator.print(f'Epoch {epoch+1}/{args.train_epochs}, Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.6f}')

        if scheduler is not None:
            scheduler.step()

        avg_train_loss = float((train_loss / max(train_count, 1)).item())
        train_losses.append(avg_train_loss)

        # Calculate Train Metrics
        if accelerator.is_main_process:
            train_mape, train_rmse, train_mae = metrics_from_statistics(
                train_metric_totals
            )
        else:
            train_mape, train_rmse, train_mae = 0.0, 0.0, 0.0

        # ===========================
        # 2. Validation Phase
        # ===========================
        avg_val_loss, val_mape, val_mae, val_rmse = vali_model(
            val_loader, model, criterion, accelerator, args
        )
        val_losses.append(avg_val_loss)

        # ===========================
        # 3. Testing Phase
        # ===========================
        if args.seal_test_during_training:
            avg_test_loss = test_mape = test_mae = test_rmse = float('nan')
        else:
            avg_test_loss, test_mape, test_mae, test_rmse = vali_model(
                test_loader, model, criterion, accelerator, args
            )
            test_losses.append(avg_test_loss)

        if accelerator.is_main_process:
            # Save metrics to history
            if not args.seal_test_during_training:
                test_metrics_history['mape'].append(test_mape)
                test_metrics_history['rmse'].append(test_rmse)
                test_metrics_history['mae'].append(test_mae)
            
            # Update best validation MAPE
            # Use <= to stay consistent with EarlyStopping behavior
            if val_mape <= best_val_mape:
                best_val_mape = val_mape
                best_epoch_info.update({
                    'epoch': epoch + 1,
                    'test_mape': test_mape,
                    'test_mae': test_mae,
                    'test_rmse': test_rmse,
                    'val_mape': val_mape,
                    'val_mae': val_mae,
                    'val_rmse': val_rmse
                })
            
            # Update final epoch training metrics
            final_train_metrics.update({
                'avg_train_loss': avg_train_loss,
                'train_mape': train_mape,
                'train_mae': train_mae,
                'train_rmse': train_rmse
            })

        # ===========================
        # 4. Logging & Saving
        # ===========================
        accelerator.wait_for_everyone()
        current_lr = optimizer.param_groups[0]['lr']
        accelerator.print(f'Epoch {epoch+1}/{args.train_epochs}:', flush=True)
        if accelerator.is_main_process:
            accelerator.print(f'  Train -> Loss: {avg_train_loss:.6f}, MAPE: {train_mape:.2f}%, RMSE: {train_rmse:.6f}, MAE: {train_mae:.6f}')
            accelerator.print(f'  Val   -> Loss: {avg_val_loss:.6f}, MAPE: {val_mape:.2f}%, RMSE: {val_rmse:.6f}, MAE: {val_mae:.6f}')
            if args.seal_test_during_training:
                accelerator.print('  Test  -> sealed during training', flush=True)
            else:
                accelerator.print(f'  Test  -> Loss: {avg_test_loss:.6f}, MAPE: {test_mape:.2f}%, RMSE: {test_rmse:.6f}, MAE: {test_mae:.6f}', flush=True)
            
            # Log all metrics to WandB
            log_values = {
                "epoch": epoch + 1,
                # Training Metrics
                "Train/Loss": avg_train_loss,
                "Train/MAE": train_mae,
                "Train/RMSE": train_rmse,
                "Train/MAPE": train_mape,
                # Validation Metrics
                "Val/MAE": val_mae,
                "Val/RMSE": val_rmse,
                "Val/MAPE": val_mape,
                # Learning Rate
                "LR": current_lr
            }
            if not args.seal_test_during_training:
                log_values.update({
                    "Test/MAE": test_mae,
                    "Test/RMSE": test_rmse,
                    "Test/MAPE": test_mape,
                })
            wandb.log(log_values)

        accelerator.print(f'  LR: {current_lr:.6e}', flush=True)

        accelerator.wait_for_everyone()
        early_stopping(epoch+1, val_mape, val_mae, 0.0 if args.seal_test_during_training else test_mae, model, checkpoint_path)
        if early_stopping.early_stop:
            accelerator.print("Early stopping")
            accelerator.set_trigger()

        if accelerator.check_trigger():
            break

    # ===========================
    # 5. Summary after training
    # ===========================
    if accelerator.is_main_process:
        accelerator.print("\n" + "="*80)
        accelerator.print("TRAINING SUMMARY")
        accelerator.print("="*80)
        
        # Print best validation MAPE and corresponding metrics
        accelerator.print(f"\nBest Validation MAPE at Epoch {best_epoch_info['epoch']}:")
        accelerator.print(f"  Validation -> MAPE: {best_epoch_info['val_mape']:.4f}%, MAE: {best_epoch_info['val_mae']:.6f}, RMSE: {best_epoch_info['val_rmse']:.6f}")
        if args.seal_test_during_training:
            accelerator.print("  Test       -> sealed; evaluated once after loading this checkpoint")
        else:
            accelerator.print(f"  Test       -> MAPE: {best_epoch_info['test_mape']:.4f}%, MAE: {best_epoch_info['test_mae']:.6f}, RMSE: {best_epoch_info['test_rmse']:.6f}")
        
        # Print final epoch training metrics
        accelerator.print(f"\nFinal Epoch (Epoch {epoch+1}) Training Metrics:")
        accelerator.print(f"  Loss: {final_train_metrics['avg_train_loss']:.6f}")
        accelerator.print(f"  MAPE: {final_train_metrics['train_mape']:.2f}%")
        accelerator.print(f"  MAE:  {final_train_metrics['train_mae']:.6f}")
        accelerator.print(f"  RMSE: {final_train_metrics['train_rmse']:.6f}")
        
        # Save key metrics to WandB summary
        wandb.run.summary["best_val_mape_epoch"] = best_epoch_info['epoch']
        wandb.run.summary["best_val_mape"] = best_epoch_info['val_mape']
        wandb.run.summary["best_val_mae_at_best_val"] = best_epoch_info['val_mae']
        wandb.run.summary["best_val_rmse_at_best_val"] = best_epoch_info['val_rmse']
        wandb.run.summary["best_test_mape_at_best_val"] = best_epoch_info['test_mape']
        wandb.run.summary["best_test_mae_at_best_val"] = best_epoch_info['test_mae']
        wandb.run.summary["best_test_rmse_at_best_val"] = best_epoch_info['test_rmse']
        wandb.run.summary["final_train_loss"] = final_train_metrics['avg_train_loss']
        
        accelerator.print("="*80)
        accelerator.print("Summary metrics have been logged to wandb")
        accelerator.print("="*80)
        accelerator.print(f'Checkpoint saved to {checkpoint_path}')
    return train_losses, val_losses, test_losses, test_metrics_history, epoch, best_epoch_info, final_train_metrics

def main():
    parser = argparse.ArgumentParser(description='SOH Trajectory Prediction')

    # Model parameters
    parser.add_argument('--model', type=str, required=True,
                        help='Model name (BatteryMFormer, DegradationQueryFormer, PatchTST, iTransformer, DLinear, CPTransformer, CPMLP, ConvTimeNet, TimeBridge, TimeMixerPP, PatchMLP, IC2ML)')
    parser.add_argument('--checkpoints', type=str, required=True,
                        help='Path to save model checkpoints')

    # Dataset parameters
    parser.add_argument('--dataset', type=str, default='MIX_large',
                        help='Dataset name')
    parser.add_argument('--root_path', type=str, default='./dataset',
                        help='Root path of dataset')
    parser.add_argument('--processed_SOH_path', type=str, default='./dataset/processed_SOH',
                        help='Root path of processed SOH trajectories')
    parser.add_argument('--input_mode', type=str, default='current_voltage',
                        choices=['current_voltage', 'soh_to_soh', 'capacity_increment'],
                        help='Input mode for model')
    parser.add_argument('--target_coordinate', type=str, default='absolute',
                        choices=['absolute', 'anchor'],
                        help='Prediction coordinate. Anchor predicts future normalized SOH relative to the last visible SOH.')
    parser.add_argument('--split_json_path', type=str, default='',
                        help='Explicit split json path. Overrides dataset/seed-based split lookup.')
    parser.add_argument('--corpus_path', type=str, default='',
                        help='Optional prebuilt corpus.npz for strict protocol data loading.')
    parser.add_argument(
        '--physical_feature_mode', type=str, default='none',
        choices=['none', 'train_fold_zscore'],
        help='Optional train-fold-only normalization for visible SOH/CE/EE features.',
    )
    parser.add_argument('--split_tag', type=str, default='',
                        help='Short tag to isolate caches/checkpoints for custom splits.')
    parser.add_argument('--prompt_embeddings_path', type=str, default='',
                        help='Optional prompt embedding pickle path. Defaults to data_provider/prompt_embeddings/Qwen3_total.pkl')
    parser.add_argument('--structured_metadata_path', type=str, default='',
                        help='Optional structured metadata json path for learnable condition embedding experiments')
    parser.add_argument('--structured_embed_dim', type=int, default=32,
                        help='Embedding dimension per structured metadata field')
    parser.add_argument('--dq_patch_length', type=int, default=15)
    parser.add_argument('--dq_patch_dim', type=int, default=64)
    parser.add_argument('--dq_num_queries', type=int, default=8)
    parser.add_argument('--dq_cycle_layers', type=int, default=2)
    parser.add_argument('--dq_anchor_count', type=int, default=128)
    parser.add_argument('--dq_pooling', type=str, default='query',
                        choices=['query', 'pyramid'])
    parser.add_argument('--dq_pyramid_bins', type=str, default='1,4,8')
    parser.add_argument('--dq_decoder', type=str, default='direct',
                        choices=['direct', 'anchor'])
    parser.add_argument('--dq_linear_initialization', type=int, default=0)

    # SOH truncation parameters
    parser.add_argument('--eol_threshold', type=float, default=0.8,
                        help='End of Life threshold (default: 0.8)')
    parser.add_argument('--truncate_start_cycle', type=int, default=100,
                        help='Start truncation from this cycle (default: 100)')

    # Model architecture parameters
    parser.add_argument('--kernel_size', type=int, default=10,
                        help='The kernel size for modeling SOC interval')
    parser.add_argument('--cnn_channels', type=int, default=16,
                        help='The number of channels in the CNN layers')
    parser.add_argument('--num_routed_experts', type=int, default=8,
                        help='The number of expert networks in one MoE layer')
    parser.add_argument('--num_shared_experts', type=int, default=2,
                        help='The number of shared expert networks in one MoE layer')
    parser.add_argument('--num_query', type=int, default=6,
                        help='The number of aging-condition queries')
    parser.add_argument('--seq_len', type=int, default=100,
                        help='Input sequence length for SOH-to-SOH mode')
    parser.add_argument('--num_slots', type=int, default=128,
                        help='Number of memory slots')
    parser.add_argument('--top_k', type=int, default=2,
                        help='Top-k selection for memory query')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Temperature for softmax in memory query')
    parser.add_argument('--pred_len', type=int, default=5000,
                        help='Prediction sequence length (max trajectory length, default: 5000 based on data statistics)')
    parser.add_argument('--d_model', type=int, default=128,
                        help='Dimension of model')
    parser.add_argument('--d_llm', type=int, default=1024,
                        help='Embedding dimension of LLM')
    parser.add_argument('--n_heads', type=int, default=4,
                        help='Number of attention heads')
    parser.add_argument('--e_layers', type=int, default=3,
                        help='Number of encoder layers')
    parser.add_argument('--e_layers2', type=int, default=3,
                        help='Number of inter-cycle encoder layers')
    parser.add_argument('--d_layers', type=int, default=1,
                        help='Number of decoder layers')
    parser.add_argument('--d_ff', type=int, default=256,
                        help='Dimension of feed-forward network')
    parser.add_argument('--d_ffs', type=int, default=256,
                        help='Dimension of feed-forward network in SOCPatchEncoder')
    parser.add_argument('--k_dim', type=int, default=4,
                        help='The number of the kept features for linear projection')
    parser.add_argument('--mem_dim', type=int, default=128,
                        help='The embedding dim of memory')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--activation', type=str, default='gelu',
                        help='Activation function')

    # Training parameters
    parser.add_argument('--train_epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='Learning rate')
    parser.add_argument('--lradj', type=str, default='constant',
                        choices=['constant', 'cosine', 'warmup_cosine'],
                        help='Learning rate adjustment')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Warmup epochs for warmup_cosine scheduler')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Weight decay')
    parser.add_argument('--use_grad_clip', action='store_true', default=False,
                        help='Enable gradient clipping')
    parser.add_argument('--grad_clip', type=float, default=0.0,
                        help='Gradient clipping value (0 means disabled)')
    parser.add_argument('--early_cycle_threshold', type=int, default=100,
                        help='Number of early cycles for input')
    parser.add_argument('--charge_discharge_length', type=int, default=100,
                        help='Length of charge/discharge curves')
    parser.add_argument('--num_segments', type=int, default=3,
                        help='Number of segments per period for hierarchical embedding')
    parser.add_argument('--use_capacity_resample', action='store_true',
                        help='Use capacity-based resampling for physical alignment')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers for data loader')
    parser.add_argument('--prefetch_factor', type=int, default=1,
                        help='Batches prefetched per worker (ignored when num_workers=0)')
    parser.add_argument('--pin_memory', dest='pin_memory', action='store_true',
                        help='Use pinned host memory for DataLoader batches')
    parser.add_argument('--no_pin_memory', dest='pin_memory', action='store_false',
                        help='Disable pinned host memory')
    parser.add_argument('--persistent_workers', dest='persistent_workers', action='store_true',
                        help='Keep DataLoader workers alive between epochs')
    parser.add_argument('--no_persistent_workers', dest='persistent_workers', action='store_false',
                        help='Restart DataLoader workers for each iterator')
    parser.set_defaults(pin_memory=True, persistent_workers=True)

    # Device and optimization parameters
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU id to use')
    parser.add_argument('--use_multi_gpu', action='store_true',
                        help='Use multiple GPUs')
    parser.add_argument('--use_amp', action='store_true',
                        help='Use automatic mixed precision training')
    parser.add_argument('--seed', type=int, default=2021,
                        help='Random seed')
    parser.add_argument('--accumulation_steps', type=int, default=1,
                        help='Gradient accumulation steps')
    parser.add_argument('--lambda_recovery', type=float, default=0.1,
                        help='Recovery loss weight')
    parser.add_argument('--lambda_mem', type=float, default=0.1,
                        help='Memory loss weight')
    parser.add_argument('--lambda_life_loss', type=float, default=0.1,
                        help='Loss weight for life prediction')
    parser.add_argument('--lambda_shape', type=float, default=0.2,
                        help='PDET relative-shape supervision weight')
    parser.add_argument('--lambda_event', type=float, default=0.05,
                        help='PDET degradation-event supervision weight')
    parser.add_argument('--lambda_eol', type=float, default=0.02,
                        help='PDET independent EOL quantile weight')
    parser.add_argument('--lambda_residual', type=float, default=0.001,
                        help='PDET residual coefficient regularization')
    parser.add_argument('--pdet_init_checkpoint', type=str, default='',
                        help='Pretrained BatteryMFormer model.safetensors')
    parser.add_argument('--pdet_shape_points', type=int, default=32)
    parser.add_argument('--pdet_bases_per_event', type=int, default=3)
    parser.add_argument('--pdet_event_layers', type=int, default=1)
    parser.add_argument('--pdet_max_residual', type=float, default=0.2)
    parser.add_argument('--pdet_dropout', type=float, default=0.1)
    parser.add_argument('--lambda_coefficient', type=float, default=0.05,
                        help='PDET v2 residual coefficient distillation weight')
    parser.add_argument('--lambda_reliability', type=float, default=0.01,
                        help='PDET v2 correction reliability weight')
    parser.add_argument('--lambda_projection', type=float, default=0.5,
                        help='PDET v2 teacher projection matching weight')
    parser.add_argument('--pdet_v2_init_checkpoint', type=str, default='')
    parser.add_argument('--pdet_v2_bases_per_event', type=int, default=3)
    parser.add_argument('--pdet_v2_event_layers', type=int, default=1)
    parser.add_argument('--pdet_v2_max_residual', type=float, default=0.2)
    parser.add_argument('--pdet_v2_teacher_ridge', type=float, default=1e-4)
    parser.add_argument('--pdet_v2_teacher_clip', type=float, default=0.95)
    parser.add_argument('--pdet_v2_dropout', type=float, default=0.1)
    parser.add_argument('--hdh_init_checkpoint', type=str, default='')
    parser.add_argument('--hms_init_checkpoint', type=str, default='')
    parser.add_argument('--hms_freeze_base', action='store_true')
    parser.add_argument('--hms_residual_anchors', type=int, default=64)
    parser.add_argument('--hms_max_residual', type=float, default=0.12)
    parser.add_argument('--hyper_init_checkpoint', type=str, default='')
    parser.add_argument('--hyper_freeze_backbone', action='store_true')
    parser.add_argument('--hyper_adapter_rank', type=int, default=8)
    parser.add_argument('--hyper_adapter_experts', type=int, default=4)
    parser.add_argument('--hyper_adapter_top_k', type=int, default=2)
    parser.add_argument('--hyper_adapter_hidden', type=int, default=64)
    parser.add_argument('--hyper_adapter_dropout', type=float, default=0.1)
    parser.add_argument('--lambda_prefix_latent', type=float, default=1.0,
                        help='Direct full-trajectory latent consistency weight')
    parser.add_argument('--lambda_prefix_relation', type=float, default=0.1,
                        help='Batch degradation-geometry consistency weight')
    parser.add_argument('--spc_teacher_checkpoint', type=str, default='')
    parser.add_argument('--spc_shape_points', type=int, default=64)
    parser.add_argument('--spc_shape_dim', type=int, default=48)
    parser.add_argument('--spc_shape_hidden', type=int, default=128)
    parser.add_argument('--spc_relative_shape', action='store_true')
    parser.add_argument('--long_prefix_teacher_view', action='store_true')
    parser.add_argument('--raw_shape_init_checkpoint', type=str, default='')
    parser.add_argument('--prefix_trajectory_pretrain_checkpoint', type=str, default='')
    parser.add_argument('--prefix_trajectory_gate_points', type=int, default=32)
    parser.add_argument('--prefix_trajectory_max_blend', type=float, default=0.5)
    parser.add_argument('--prefix_trajectory_source_eol_threshold', type=float, default=0.8)
    parser.add_argument('--encoder_pretrain_checkpoint', type=str, default='')
    parser.add_argument('--encoder_pretrain_strength', type=float, default=0.1)
    parser.add_argument('--encoder_pretrain_finetune', action='store_true')
    parser.add_argument('--hdh_feature_paths', nargs=3, default=[])
    parser.add_argument('--hdh_run_roots', nargs=3, default=[])
    parser.add_argument('--hdh_base_weights', nargs=4, type=float,
                        default=[0.23625, 0.23625, 0.2025, 0.325])
    parser.add_argument('--hdh_hidden_dim', type=int, default=128)
    parser.add_argument('--hdh_heads', type=int, default=4)
    parser.add_argument('--hdh_event_layers', type=int, default=2)
    parser.add_argument('--hdh_hypothesis_anchors', type=int, default=64)
    parser.add_argument('--hdh_correction_anchors', type=int, default=64)
    parser.add_argument('--hdh_max_correction', type=float, default=0.15)
    parser.add_argument('--hdh_dropout', type=float, default=0.15)
    parser.add_argument('--lambda_hdh_correction', type=float, default=0.20)
    parser.add_argument('--lambda_hdh_event', type=float, default=0.05)
    parser.add_argument('--lambda_hdh_smoothness', type=float, default=0.01)
    parser.add_argument('--lambda_hdh_magnitude', type=float, default=0.001)
    # Cache and resume parameters
    parser.add_argument('--cache_root', type=str, default='./.cache',
                        help='Root directory for cache')
    parser.add_argument('--cache_seed', type=int, default=None,
                        help='Optional fixed seed used only in cache keys for an immutable split')
    parser.add_argument('--force_reload', action='store_true',
                        help='Force reload data from disk (ignore cache)')
    parser.add_argument('--resume_existing', action='store_true',
                        help='Resume training from existing checkpoint')
    parser.add_argument('--evaluation_only', action='store_true',
                        help='Load an existing checkpoint and export test metrics without training')
    parser.add_argument('--validation_only', action='store_true',
                        help='With evaluation_only, export validation predictions without touching test')
    parser.add_argument('--seal_test_during_training', action='store_true',
                        help='Do not evaluate test data until the best validation checkpoint is selected')
    parser.add_argument('--export_predictions_dir', type=str, default='',
                        help='Directory for final per-sample and per-cell prediction metrics')
    parser.add_argument('--export_prediction_arrays', action='store_true',
                        help='Also export full prediction, target, and mask arrays')
    parser.add_argument('--export_validation_predictions_dir', type=str, default='',
                        help='In evaluation-only mode, also export validation predictions')
    parser.add_argument('--export_train_predictions_dir', type=str, default='',
                        help='In evaluation-only mode, also export train-split predictions')
    parser.add_argument('--wandb_project', type=str, default='BattMFormer_paper',
                        help='Weights & Biases project name')
    parser.add_argument('--wandb_group', type=str, default='',
                        help='Weights & Biases group name')
    parser.add_argument('--wandb_name', type=str, default='',
                        help='Weights & Biases run name')
    parser.add_argument('--wandb_tags', type=str, default='',
                        help='Comma-separated Weights & Biases tags')

    # Additional model-specific parameters
    parser.add_argument('--factor', type=int, default=1,
                        help='Attention factor for sparse attention')
    parser.add_argument('--task_name', type=str, default='soh_forecast',
                        help='Task name')
    parser.add_argument('--moving_avg', type=int, default=25,
                        help='Moving average window size (for Autoformer)')
    parser.add_argument('--label_len', type=int, default=48,
                        help='Label length (for Autoformer)')
    parser.add_argument('--patch_len', type=int, default=16,
                        help='Patch length (for PatchTST)')
    parser.add_argument('--stride', type=int, default=8,
                        help='Stride (for PatchTST and WPMixer)')
    # WPMixer specific parameters
    parser.add_argument('--tfactor', type=int, default=5,
                        help='Token mixer expansion factor (for WPMixer)')
    parser.add_argument('--dfactor', type=int, default=5,
                        help='Embedding mixer expansion factor (for WPMixer)')
    parser.add_argument('--wavelet', type=str, default='db2',
                        help='Wavelet name for decomposition (for WPMixer)')
    parser.add_argument('--level', type=int, default=1,
                        help='Wavelet decomposition level (for WPMixer)')
    parser.add_argument('--no_decomposition', action='store_true',
                        help='Disable wavelet decomposition (for WPMixer ablation)')
    parser.add_argument('--embedding_dropout', type=float, default=0.1,
                        help='Embedding dropout rate (for WPMixer)')
    parser.add_argument('--enc_in', type=int, default=3,
                        help='Encoder input size')

    # TimeMixer specific parameters
    parser.add_argument('--down_sampling_window', type=int, default=2,
                        help='Down sampling window size (for TimeMixer)')
    parser.add_argument('--down_sampling_layers', type=int, default=2,
                        help='Number of down sampling layers (for TimeMixer)')
    parser.add_argument('--down_sampling_method', type=str, default='avg',
                        choices=['avg', 'max', 'conv'],
                        help='Down sampling method (for TimeMixer)')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='Channel independence flag: 0 or 1 (for TimeMixer)')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        choices=['moving_avg', 'dft_decomp'],
                        help='Decomposition method (for TimeMixer)')
    parser.add_argument('--use_norm', type=int, default=1,
                        help='Whether to use normalization: 0 or 1 (for TimeMixer)')

    # TimeMixer++ specific parameters
    parser.add_argument('--num_kernels', type=int, default=6,
                        help='Number of kernels in Inception block (for TimeMixer++)')
    parser.add_argument('--channel_mixing', action='store_true',
                        help='Enable channel mixing attention (for TimeMixer++)')

    # MultiPatchFormer specific parameters
    parser.add_argument('--use_cycle_encode', action='store_true',
                        help='Use CycleEncoder for memory-efficient input (for MultiPatchFormer)')

    # IC2ML specific parameters
    parser.add_argument('--horizon', type=int, default=5000, help='')
    parser.add_argument('--context', type=int, default=100, help='')

    # ConvTimeNet specific parameters
    parser.add_argument('--patch_ks', type=int, default=300,
                        help='Patch kernel size (for ConvTimeNet)')
    parser.add_argument('--patch_sd', type=int, default=300,
                        help='Patch stride (for ConvTimeNet)')
    parser.add_argument('--dw_ks', type=str, default='11,15,21,29,39,51',
                        help='Depthwise conv kernel sizes, comma-separated (for ConvTimeNet)')
    parser.add_argument('--padding_patch', type=str, default='end',
                        help='Patch padding mode (for ConvTimeNet)')
    parser.add_argument('--re_param', type=int, default=1,
                        help='Enable reparameterization: 0 or 1 (for ConvTimeNet)')
    parser.add_argument('--re_param_kernel', type=int, default=3,
                        help='Small kernel size for reparameterization (for ConvTimeNet)')
    parser.add_argument('--enable_res_param', type=int, default=1,
                        help='Enable learnable residual parameter: 0 or 1 (for ConvTimeNet)')
    parser.add_argument('--head_dropout', type=float, default=0.0,
                        help='Head dropout rate (for ConvTimeNet)')
    parser.add_argument('--revin', type=int, default=0,
                        help='Enable RevIN: 0 or 1 (for ConvTimeNet)')
    parser.add_argument('--affine', type=int, default=0,
                        help='RevIN affine: 0 or 1 (for ConvTimeNet)')
    parser.add_argument('--subtract_last', type=int, default=0,
                        help='RevIN subtract last: 0 or 1 (for ConvTimeNet)')
    parser.add_argument('--deformable', type=int, default=1,
                        help='Enable deformable patching: 0 or 1 (for ConvTimeNet)')

    # Few-shot learning parameters
    parser.add_argument('--fewshot_ratio', type=float, default=None,
                        help='Ratio of training data to use for few-shot learning (e.g., 0.5 for 50%)')

    args = parser.parse_args()


    # Set random seed
    set_seed(args.seed)

    # Create checkpoint directory
    os.makedirs(args.checkpoints, exist_ok=True)

    args_json_path = os.path.join(args.checkpoints, "args.json")
    with open(args_json_path, "w") as f:
        json.dump(args.__dict__, f)

    # ===== Create Accelerator for distributed training =====
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

    # Check if DeepSpeed config exists
    deepspeed_config_path = './ds_config_zero2.json'
    if os.path.exists(deepspeed_config_path) and args.use_multi_gpu:
        deepspeed_plugin = DeepSpeedPlugin(hf_ds_config=deepspeed_config_path)
        accelerator = Accelerator(
            kwargs_handlers=[ddp_kwargs],
            deepspeed_plugin=deepspeed_plugin,
            gradient_accumulation_steps=args.accumulation_steps,
            mixed_precision='fp16' if args.use_amp else 'no',
            dataloader_config=DataLoaderConfiguration(
                non_blocking=bool(args.pin_memory)
            ),
        )
    else:
        # Standard DDP without DeepSpeed
        accelerator = Accelerator(
            kwargs_handlers=[ddp_kwargs],
            gradient_accumulation_steps=args.accumulation_steps,
            mixed_precision='fp16' if args.use_amp else 'no',
            dataloader_config=DataLoaderConfiguration(
                non_blocking=bool(args.pin_memory)
            ),
        )

    # Print configuration
    accelerator.print(f'Using {accelerator.num_processes} GPU(s)')
    accelerator.print(f'Model: {args.model}')
    accelerator.print(f'Dataset: {args.dataset}')
    accelerator.print(f'Mixed Precision: {accelerator.mixed_precision}')

    # Initialize WandB (main process only)
    if accelerator.is_main_process:
        wandb_name = args.wandb_name or f"{args.model}_{args.dataset}"
        wandb_kwargs = {
            'project': args.wandb_project,
            'config': args.__dict__,
            'name': wandb_name,
        }
        if args.wandb_group:
            wandb_kwargs['group'] = args.wandb_group
        wandb_tags = parse_wandb_tags(args.wandb_tags)
        if wandb_tags is not None:
            wandb_kwargs['tags'] = wandb_tags
        wandb.init(
            **wandb_kwargs
        )

    # Get model
    accelerator.print(args)
    model = get_model(args)
    maybe_initialize_hms_model(model, args, accelerator)
    maybe_initialize_hyper_model(model, args, accelerator)
    maybe_initialize_encoder_pretraining(model, args, accelerator)
    maybe_resume_model(model, args, accelerator)

    # Print model info (only on main process)
    if accelerator.is_main_process:
        print_detailed_parameters(model, accelerator)

    # Create data loaders (Load ALL loaders here)
    accelerator.print('Loading training data...')
    train_set, train_loader = data_provider_soh(args, 'train', args.input_mode)
    label_scaler = train_set.label_scaler

    accelerator.print('Loading validation data...')
    _, val_loader = data_provider_soh(args, 'val', args.input_mode, label_scaler)
    
    accelerator.print('Loading test data...')
    _, test_loader = data_provider_soh(args, 'test', args.input_mode, label_scaler)

    accelerator.wait_for_everyone()
    joblib.dump(label_scaler, f'{args.checkpoints}/label_scaler') # save the label scaler
    # Define optimizer and loss function
    optimizer = optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = masked_mse_loss

    # Create learning rate scheduler
    scheduler = None
    if args.lradj == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.train_epochs, eta_min=1e-8)
        accelerator.print(f'Using CosineAnnealingLR scheduler')
    elif args.lradj == 'warmup_cosine':
        def lr_lambda(epoch):
            if epoch < args.warmup_epochs:
                return float(epoch + 1) / float(args.warmup_epochs)
            progress = (epoch - args.warmup_epochs) / max(1, args.train_epochs - args.warmup_epochs)
            return 0.5 * (1.0 + np.cos(np.pi * progress))
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        accelerator.print(f'Using WarmupCosine scheduler with {args.warmup_epochs} warmup epochs')

    # ===== Prepare model, optimizer, dataloaders with Accelerator =====
    # Note: We now include test_loader in prepare
    model, optimizer, train_loader, val_loader, test_loader = accelerator.prepare(
        model, optimizer, train_loader, val_loader, test_loader
    )

    if args.evaluation_only:
        if not args.resume_existing:
            raise ValueError('--evaluation_only requires --resume_existing')
        evaluation_model = accelerator.unwrap_model(model)
        export_dir = args.export_predictions_dir or os.path.join(
            args.checkpoints, 'complexity_evaluation'
        )
        if args.export_train_predictions_dir:
            train_result = evaluate_detailed(
                train_loader,
                evaluation_model,
                criterion,
                accelerator,
                args,
                args.export_train_predictions_dir,
            )
            accelerator.print(json.dumps({'train': train_result}, indent=2))
        if args.export_validation_predictions_dir:
            validation_result = evaluate_detailed(
                val_loader,
                evaluation_model,
                criterion,
                accelerator,
                args,
                args.export_validation_predictions_dir,
            )
            accelerator.print(json.dumps({'validation': validation_result}, indent=2))
        if args.validation_only:
            if accelerator.is_local_main_process and wandb.run is not None:
                wandb.finish()
            return
        result = evaluate_detailed(
            test_loader,
            evaluation_model,
            criterion,
            accelerator,
            args,
            export_dir,
        )
        accelerator.print(json.dumps(result, indent=2))
        if accelerator.is_local_main_process and wandb.run is not None:
            wandb.finish()
        return

    if scheduler is not None:
        scheduler = accelerator.prepare(scheduler)

    # Train model
    accelerator.print('\nStarting training...')
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    # Pass test_loader to train function
    train_losses, val_losses, test_losses, test_metrics_history, epoch, best_epoch_info, final_train_metrics = train(
        model, train_loader, val_loader, test_loader,
        optimizer, criterion, accelerator, args, scheduler=scheduler
    )

    final_evaluation = None
    if args.seal_test_during_training:
        accelerator.wait_for_everyone()
        best_model = accelerator.unwrap_model(model)
        load_checkpoint_in_model(best_model, args.checkpoints)
        final_val = vali_model(val_loader, best_model, criterion, accelerator, args)
        best_epoch_info.update({
            'val_mape': final_val[1], 'val_mae': final_val[2], 'val_rmse': final_val[3],
        })
        if args.export_validation_predictions_dir:
            final_validation = evaluate_detailed(
                val_loader,
                best_model,
                criterion,
                accelerator,
                args,
                args.export_validation_predictions_dir,
            )
        else:
            final_validation = None
        if args.validation_only:
            final_evaluation = {
                'selection_only': True,
                'validation': final_validation,
                'test_access': 'not_accessed',
            }
            accelerator.print('Selection-only run complete; test data was not accessed.')
        else:
            final_test = vali_model(test_loader, best_model, criterion, accelerator, args)
            best_epoch_info.update({
                'test_mape': final_test[1], 'test_mae': final_test[2],
                'test_rmse': final_test[3],
            })
            export_dir = args.export_predictions_dir or os.path.join(args.checkpoints, 'final_evaluation')
            final_evaluation = evaluate_detailed(
                test_loader, best_model, criterion, accelerator, args, export_dir
            )
            accelerator.print(
                f"Final sealed test -> MAPE: {final_test[1]:.4f}%, "
                f"RMSE: {final_test[3]:.6f}, MAE: {final_test[2]:.6f}"
            )

    end_time = time.time()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    accelerator.print(f'\nTraining completed in {end_time - start_time:.2f} seconds')

    # Save training history for hyperparameter search
    if accelerator.is_local_main_process:
        unwrapped_model = accelerator.unwrap_model(model)
        total_parameters = sum(p.numel() for p in unwrapped_model.parameters())
        trainable_parameters = sum(
            p.numel() for p in unwrapped_model.parameters() if p.requires_grad
        )
        resource_metrics = {
            'model': args.model,
            'gpu_name': (
                torch.cuda.get_device_name(torch.cuda.current_device())
                if torch.cuda.is_available() else 'cpu'
            ),
            'total_parameters': total_parameters,
            'trainable_parameters': trainable_parameters,
            'trainable_fraction': trainable_parameters / max(total_parameters, 1),
            'train_seconds': end_time - start_time,
            'gpu_hours': (end_time - start_time) / 3600.0 if torch.cuda.is_available() else 0.0,
            'peak_allocated_mb': (
                torch.cuda.max_memory_allocated() / (1024 ** 2)
                if torch.cuda.is_available() else 0.0
            ),
            'peak_reserved_mb': (
                torch.cuda.max_memory_reserved() / (1024 ** 2)
                if torch.cuda.is_available() else 0.0
            ),
            'inference_seconds': (
                final_evaluation.get('inference_seconds') if final_evaluation else None
            ),
            'inference_ms_per_prefix': (
                final_evaluation.get('inference_ms_per_prefix')
                if final_evaluation else None
            ),
        }
        Path(args.checkpoints).mkdir(parents=True, exist_ok=True)
        (Path(args.checkpoints) / 'resource_metrics.json').write_text(
            json.dumps(resource_metrics, indent=2), encoding='utf-8'
        )
        history = {
            'final_val_mape': best_epoch_info['val_mape'],
            'final_val_mae': best_epoch_info['val_mae'],
            'final_val_rmse': best_epoch_info['val_rmse'],
            'final_test_mape': best_epoch_info['test_mape'],
            'final_test_mae': best_epoch_info['test_mae'],
            'final_test_rmse': best_epoch_info['test_rmse'],
            'best_epoch': best_epoch_info['epoch'],
            'total_epochs': epoch + 1,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'test_losses': test_losses,
            'test_access': (
                'not_accessed_selection_only' if args.validation_only else
                'once_after_best_validation_checkpoint_selection'
                if args.seal_test_during_training else 'every_epoch'
            ),
            'final_evaluation': final_evaluation,
            'resource_metrics': resource_metrics,
        }
        history_path = os.path.join(args.checkpoints, 'training_history.pkl')
        with open(history_path, 'wb') as f:
            pickle.dump(history, f)
        accelerator.print(f'Training history saved to {history_path}')

    accelerator.set_trigger()
    if accelerator.check_trigger() and accelerator.is_local_main_process and wandb.run is not None:
        wandb.finish()


if __name__ == '__main__':
    main()
