import torch
from torch.utils.data import DataLoader
# Use optimized version with caching
from data_provider.data_loader_soh_optimized import Dataset_SOH_Forecasting, Dataset_SOH_to_SOH, Dataset_IC2ML, collate_fn_soh, collate_fn_ic2ml
from data_provider.corpus_dataset import CorpusDatasetSOH


def dataloader_runtime_kwargs(args, flag=None):
    """Build worker options while remaining valid for ``num_workers=0``."""
    num_workers = max(0, int(getattr(args, 'num_workers', 0)))
    kwargs = {
        'num_workers': num_workers,
        'pin_memory': bool(getattr(args, 'pin_memory', True)),
    }
    if num_workers > 0:
        prefetch_factor = int(getattr(args, 'prefetch_factor', 1))
        if prefetch_factor < 1:
            raise ValueError('prefetch_factor must be >= 1 when num_workers > 0')
        kwargs.update({
            # Keeping validation workers alive alongside the persistent train
            # pool retains multiple prefetched ~250 MiB formal batches and can
            # force Windows into paging.  Validation workers still run in
            # parallel, but exit after each validation pass.
            'persistent_workers': (
                bool(getattr(args, 'persistent_workers', True))
                if flag in (None, 'train') else False
            ),
            'prefetch_factor': prefetch_factor,
        })
    return kwargs


def preserve_legacy_dataloader_rng(loader):
    """Match the RNG consumption of a non-persistent DataLoader iterator.

    PyTorch draws a CPU base seed whenever a normal DataLoader iterator is
    created.  A persistent-worker loader reuses its iterator after epoch one
    and omits that draw, which otherwise changes subsequent shuffle orders.
    Consuming the omitted scalar keeps the original seed/order contract while
    retaining persistent workers.  Accelerator wrappers expose the underlying
    DataLoader through ``base_dataloader``.
    """
    base_loader = loader
    seen = set()
    while hasattr(base_loader, 'base_dataloader') and id(base_loader) not in seen:
        seen.add(id(base_loader))
        base_loader = base_loader.base_dataloader
    if (
        getattr(base_loader, 'persistent_workers', False)
        and getattr(base_loader, '_iterator', None) is not None
    ):
        torch.empty((), dtype=torch.int64).random_()


def data_provider_soh(args, flag, input_mode='current_voltage', label_scaler=None):
    """
    Data provider for SOH trajectory prediction
    
    Args:
        args: Configuration arguments
        flag: 'train', 'val', or 'test'
        input_mode: 'current_voltage' or 'soh_to_soh' or 'capacity_increment'
    """
    
    # Select dataset based on input mode
    if getattr(args, 'corpus_path', '') and input_mode == 'current_voltage':
        Data = CorpusDatasetSOH
    elif input_mode == 'soh_to_soh':
        Data = Dataset_SOH_to_SOH
    elif input_mode == 'capacity_increment':
        Data = Dataset_IC2ML
    else:
        Data = Dataset_SOH_Forecasting
    
    # Determine if shuffle is needed
    shuffle_flag = (flag == 'train')
    
    # Set batch size
    batch_size = args.batch_size if hasattr(args, 'batch_size') else 32
    
    # Create dataset
    if input_mode == 'soh_to_soh' or input_mode == 'capacity_increment':
        data_set = Data(
            args=args,
            flag=flag,
            max_trajectory_len=args.pred_len if hasattr(args, 'pred_len') else 5000,
            label_scaler=label_scaler
        )
    else:
        data_set = Data(
            args=args,
            flag=flag,
            input_mode=input_mode,
            max_trajectory_len=args.pred_len if hasattr(args, 'pred_len') else 5000,
            label_scaler=label_scaler
        )
    
    # Create dataloader.  PyTorch rejects persistent_workers/prefetch_factor
    # when num_workers=0, so those options are added only for worker processes.
    runtime_kwargs = dataloader_runtime_kwargs(args, flag=flag)
    if input_mode == 'capacity_increment':
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            drop_last=False,
            collate_fn=collate_fn_ic2ml,
            **runtime_kwargs,
        )
    else:
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            drop_last=False,
            collate_fn=collate_fn_soh,
            **runtime_kwargs,
        )
    
    return data_set, data_loader
