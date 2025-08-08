#!/usr/bin/env python3
"""
Inference-only script for nuScenes dataset - saves predictions without requiring ground truth
Bypasses occupancy GT requirements by using a simplified dataset wrapper
"""

import os
import sys
import utils
import logging
import argparse
import importlib
import pickle
import time
import torch
import torch.distributed
import torch.distributed as dist
import torch.backends.cudnn as cudnn
from mmcv import Config
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import load_checkpoint
from mmdet.apis import set_random_seed, multi_gpu_test, single_gpu_test
from mmdet3d.datasets import build_dataset, build_dataloader
from mmdet3d.models import build_model


class InferenceOnlyDataset:
    """Wrapper to bypass occupancy GT requirements for inference-only"""
    
    def __init__(self, original_dataset):
        self.original_dataset = original_dataset
        self.data_infos = original_dataset.data_infos
        self.CLASSES = getattr(original_dataset, 'CLASSES', None)
        self.modality = getattr(original_dataset, 'modality', {})
        
        # Create dummy token2scene mapping using just tokens
        self.token2scene = {}
        for i, data_info in enumerate(self.data_infos):
            token = data_info.get('token', f'sample_{i:06d}')
            # Use a dummy scene name if not available
            self.token2scene[token] = data_info.get('scene_token', 'unknown_scene')
            data_info['scene_name'] = self.token2scene[token]
        
        logging.info(f"Created token2scene mapping for {len(self.token2scene)} samples")
    
    def __len__(self):
        return len(self.data_infos)
    
    def __getitem__(self, idx):
        return self.original_dataset[idx]
    
    def __getattr__(self, name):
        # Delegate other attributes to the original dataset
        return getattr(self.original_dataset, name)


def convert_to_numpy(data):
    """Recursively convert torch tensors to numpy arrays"""
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    elif isinstance(data, dict):
        return {key: convert_to_numpy(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [convert_to_numpy(item) for item in data]
    elif isinstance(data, tuple):
        return tuple(convert_to_numpy(item) for item in data)
    else:
        return data


def save_predictions(dataset, results, output_dir):
    """Save predictions as individual .pkl files for visualization"""
    os.makedirs(output_dir, exist_ok=True)
    
    logging.info(f'Saving {len(results)} predictions to {output_dir}')
    
    for i, result in enumerate(results):
        try:
            # Convert all tensors to numpy
            result_numpy = convert_to_numpy(result)
            
            # Get sample info from dataset if available
            sample_info = {}
            if hasattr(dataset, 'data_infos') and i < len(dataset.data_infos):
                data_info = dataset.data_infos[i]
                sample_info = {
                    'token': data_info.get('token', f'sample_{i:06d}'),
                    'scene_token': data_info.get('scene_token', 'unknown'),
                    'timestamp': data_info.get('timestamp', time.time()),
                }
            else:
                sample_info = {
                    'token': f'sample_{i:06d}',
                    'scene_token': 'unknown',
                    'timestamp': time.time(),
                }
            
            # Create output dictionary
            output_dict = {
                'sample_idx': i,
                'frame_id': f"{i:06d}",
                **sample_info,
                'inference_timestamp': time.time(),
            }
            
            # Add all prediction results
            for key, value in result_numpy.items():
                if value is not None:
                    output_dict[key] = value
            
            # Save as pickle file
            pkl_path = os.path.join(output_dir, f"nuscenes_pred_{i:06d}.pkl")
            with open(pkl_path, 'wb') as f:
                pickle.dump(output_dict, f)
            
            if (i + 1) % 50 == 0:
                logging.info(f'Saved {i + 1} predictions...')
                
        except Exception as e:
            logging.error(f'Failed to save prediction {i}: {e}')
            continue
    
    logging.info(f'All predictions saved to {output_dir}')
    
    # Show sample output info
    if results:
        sample_result = results[0]
        if isinstance(sample_result, dict):
            logging.info(f'Sample prediction keys: {list(sample_result.keys())}')
            for key, value in sample_result.items():
                if hasattr(value, 'shape'):
                    logging.info(f'  {key}: shape {value.shape}, dtype {value.dtype}')
                elif hasattr(value, '__len__'):
                    logging.info(f'  {key}: length {len(value)}')


def main():
    parser = argparse.ArgumentParser(description='nuScenes inference-only - save predictions without ground truth')
    parser.add_argument('--config', required=True, help='Config file path')
    parser.add_argument('--weights', required=True, help='Checkpoint file path')
    parser.add_argument('--output_dir', default='output_preds/', 
                       help='Output directory for prediction .pkl files')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Maximum number of samples to process (default: all)')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=1)
    args = parser.parse_args()

    # Parse configs
    cfgs = Config.fromfile(args.config)

    # Register custom modules
    importlib.import_module('models')
    importlib.import_module('loaders')

    # MMCV logging setup
    from mmcv.utils.logging import logger_initialized
    logger_initialized['root'] = logging.Logger(__name__, logging.WARNING)
    logger_initialized['mmcv'] = logging.Logger(__name__, logging.WARNING)

    # Check GPU availability
    assert torch.cuda.is_available(), "CUDA is required"

    # Determine local_rank and world_size
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    
    if 'WORLD_SIZE' not in os.environ:
        os.environ['WORLD_SIZE'] = str(args.world_size)

    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])

    if local_rank == 0:
        utils.init_logging(None, getattr(cfgs, 'debug', False))
    else:
        logging.root.disabled = True

    logging.info('Using GPU: %s' % torch.cuda.get_device_name(local_rank))
    torch.cuda.set_device(local_rank)

    if world_size > 1:
        logging.info('Initializing DDP with %d GPUs...' % world_size)
        dist.init_process_group('nccl', init_method='env://')

    logging.info('Setting random seed: 0')
    set_random_seed(0, deterministic=True)
    cudnn.benchmark = True

    # Build validation dataset - try with and without occupancy GT
    logging.info('Loading validation set from %s' % cfgs.data.val.data_root)
    
    try:
        # First try to build dataset normally
        val_dataset = build_dataset(cfgs.data.val)
        logging.info("Dataset loaded successfully")
    except KeyError as e:
        logging.warning(f"Failed to load dataset with occupancy GT: {e}")
        logging.info("Attempting to build dataset without occupancy GT requirements...")
        
        # Modify config to remove occupancy GT requirement
        val_config = cfgs.data.val.copy()
        if 'occ_gt_root' in val_config:
            del val_config['occ_gt_root']
        
        # Try to build the basic nuScenes dataset first
        try:
            from mmdet3d.datasets import NuScenesDataset
            val_config['type'] = 'NuScenesDataset'
            base_dataset = build_dataset(val_config)
            val_dataset = InferenceOnlyDataset(base_dataset)
            logging.info("Successfully created inference-only dataset wrapper")
        except Exception as e2:
            logging.error(f"Failed to create inference dataset: {e2}")
            raise e2
    
    # Limit samples if requested
    original_length = len(val_dataset)
    if args.max_samples and args.max_samples < original_length:
        logging.info(f'Limiting dataset to {args.max_samples} samples (original: {original_length})')
        val_dataset.data_infos = val_dataset.data_infos[:args.max_samples]
    
    logging.info(f'Dataset contains {len(val_dataset)} samples')
    
    # Build dataloader
    val_loader = build_dataloader(
        val_dataset,
        samples_per_gpu=args.batch_size,
        workers_per_gpu=cfgs.data.workers_per_gpu,
        num_gpus=world_size,
        dist=world_size > 1,
        shuffle=False,
        seed=0,
    )

    # Build model
    logging.info('Creating model: %s' % cfgs.model.type)
    model = build_model(cfgs.model)
    model.cuda()

    if world_size > 1:
        model = MMDistributedDataParallel(model, [local_rank], broadcast_buffers=False)
    else:
        model = MMDataParallel(model, [0])

    # Load checkpoint
    if os.path.isfile(args.weights):
        logging.info('Loading checkpoint from %s' % args.weights)
        load_checkpoint(
            model, args.weights, map_location='cuda', strict=False,
            logger=logging.Logger(__name__, logging.ERROR)
        )
    else:
        logging.error(f'Checkpoint not found: {args.weights}')
        return

    # Set model to evaluation mode
    model.eval()

    # Run inference with debug prints
    logging.info('Starting inference...')
    start_time = time.time()
    
    # Debug: Check the first batch to see actual tensor shapes
    logging.info('=== DEBUG: Checking first batch tensor shapes ===')
    for i, data in enumerate(val_loader):
        if i == 0:  # Only check first batch
            logging.info(f'Data keys: {list(data.keys())}')
            
            # Check img_metas for temporal information
            if 'img_metas' in data:
                img_metas = data['img_metas']
                if hasattr(img_metas, 'data') and len(img_metas.data) > 0:
                    meta = img_metas.data[0]
                    if isinstance(meta, list) and len(meta) > 0:
                        sample_meta = meta[0]
                        logging.info(f'Sample metadata keys: {list(sample_meta.keys()) if isinstance(sample_meta, dict) else "Not a dict"}')
                        
                        # Check for temporal-related fields
                        temporal_fields = ['img_timestamp', 'sweeps', 'filename', 'lidar2img']
                        for field in temporal_fields:
                            if isinstance(sample_meta, dict) and field in sample_meta:
                                value = sample_meta[field]
                                if isinstance(value, list):
                                    logging.info(f'{field} length: {len(value)}')
                                    if len(value) <= 10:  # Show first few items if not too many
                                        logging.info(f'{field} sample values: {value[:3]}...')
                                else:
                                    logging.info(f'{field}: {type(value)} {str(value)[:100]}...')
                
            if 'img' in data:
                img_container = data['img']
                logging.info(f'Image container type: {type(img_container)}')
                if hasattr(img_container, 'data'):
                    logging.info(f'Image container data length: {len(img_container.data)}')
                    if len(img_container.data) > 0:
                        img_tensor = img_container.data[0]
                        logging.info(f'Raw image tensor shape: {img_tensor.shape}')
                        logging.info(f'Image tensor dtype: {img_tensor.dtype}')
                        logging.info(f'Image tensor device: {img_tensor.device}')
                        
                        # If it's 4D, analyze the dimensions
                        if len(img_tensor.shape) == 4:
                            total_views, channels, height, width = img_tensor.shape
                            logging.info(f'  Total views: {total_views}')
                            logging.info(f'  Channels: {channels}')
                            logging.info(f'  Height: {height}')
                            logging.info(f'  Width: {width}')
                            
                            # Check if it matches expected temporal format
                            if total_views == 48:  # 6 cameras * 8 frames
                                logging.info('  ✓ Matches expected temporal format (6 cameras × 8 frames)')
                            elif total_views == 6:  # Just 6 cameras
                                logging.info('  ! Only 6 views detected - likely missing temporal dimension')
                            else:
                                logging.info(f'  ? Unexpected view count: {total_views}')
                        
                        # If it's 5D, analyze the dimensions
                        elif len(img_tensor.shape) == 5:
                            batch_size, dim2, dim3, height, width = img_tensor.shape
                            logging.info(f'  Batch size: {batch_size}')
                            logging.info(f'  Dim 2: {dim2}')
                            logging.info(f'  Dim 3: {dim3}')
                            logging.info(f'  Height: {height}')
                            logging.info(f'  Width: {width}')
                            
                            if dim2 == 6 and dim3 == 3:
                                logging.info('  ! Format [batch, 6_cameras, 3_channels, H, W] - missing temporal dimension')
                            elif dim2 == 48 and dim3 == 3:
                                logging.info('  ✓ Format [batch, 48_views, 3_channels, H, W] - has temporal dimension')
                            else:
                                logging.info(f'  ? Unexpected 5D format')
                else:
                    logging.info('Image container has no data attribute')
            else:
                logging.info('No img key found in data')
            
        break  # Only check first batch
    
    logging.info('=== End DEBUG section ===')
    
    if world_size > 1:
        results = multi_gpu_test(model, val_loader, gpu_collect=True)
    else:
        results = single_gpu_test(model, val_loader)
    
    inference_time = time.time() - start_time
    logging.info(f'Inference completed in {inference_time:.2f} seconds')
    logging.info(f'Generated {len(results)} predictions')

    # Save predictions instead of evaluating
    if local_rank == 0:
        save_predictions(val_dataset, results, args.output_dir)
        
        logging.info('=== nuScenes Inference Complete ===')
        logging.info(f'Predictions saved to: {args.output_dir}')
        logging.info(f'Total samples processed: {len(results)}')
        if len(results) > 0:
            avg_time = inference_time / len(results)
            logging.info(f'Average inference time: {avg_time:.4f}s per sample')


if __name__ == '__main__':
    main()
