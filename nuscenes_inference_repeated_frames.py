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


def repeat_first_frames(data, num_cameras=6, num_frames=8):
    """
    Replace temporal frames with repeated first frames to simulate standstill.
    Only modifies the 'img' tensor, keeps everything else the same.
    """
    if 'img' not in data:
        return data
    
    img_container = data['img']
    if not hasattr(img_container, 'data') or len(img_container.data) == 0:
        return data
    
    # Get the image tensor (batch_size=1, so take first item)
    img_tensor = img_container.data[0]  # Actual shape: [1, 6, 3, 256, 704]
    
    # Handle the actual tensor format: [batch_size, num_cameras, channels, height, width]
    if len(img_tensor.shape) == 5:
        batch_size, cameras, channels, height, width = img_tensor.shape
        
        if cameras == num_cameras:
            # This is the current frame format - we need to expand it to temporal format
            # Convert [1, 6, 3, H, W] to [1, 6*8, 3, H, W] by repeating each camera 8 times
            
            # Reshape to separate temporal dimension: [1, 6, 1, 3, H, W]
            expanded = img_tensor.unsqueeze(2)  # [1, 6, 1, 3, H, W]
            
            # Repeat across temporal dimension: [1, 6, 8, 3, H, W]
            repeated = expanded.repeat(1, 1, num_frames, 1, 1, 1)
            
            # Reshape to expected format: [1, 48, 3, H, W]
            final_tensor = repeated.view(batch_size, cameras * num_frames, channels, height, width)
            
            # Replace in container
            img_container.data[0] = final_tensor
            
            logging.info(f"Successfully repeated frames: {img_tensor.shape} -> {final_tensor.shape}")
            
        else:
            logging.warning(f"Unexpected number of cameras: {cameras}, expected {num_cameras}")
    
    elif len(img_tensor.shape) == 4:
        # Handle [48, 3, H, W] format if it appears
        total_views, channels, height, width = img_tensor.shape
        expected_total = num_cameras * num_frames
        
        if total_views == expected_total:
            # Reshape to [8, 6, 3, H, W]
            reshaped = img_tensor.view(num_frames, num_cameras, channels, height, width)
            
            # Take first frame [1, 6, 3, H, W] and repeat it 8 times
            first_frame = reshaped[0:1]  
            repeated_frames = first_frame.repeat(num_frames, 1, 1, 1, 1)  # [8, 6, 3, H, W]
            
            # Reshape back to [48, 3, H, W]
            repeated_tensor = repeated_frames.view(expected_total, channels, height, width)
            
            # Replace in container
            img_container.data[0] = repeated_tensor
            
            logging.info(f"Successfully repeated frames: {img_tensor.shape} -> {repeated_tensor.shape}")
        else:
            logging.warning(f"Unexpected total views: {total_views}, expected {expected_total}")
    
    else:
        logging.warning(f"Unexpected tensor shape: {img_tensor.shape}")
    
    return data


def single_gpu_test_repeated_frames(model, data_loader):
    """Modified single_gpu_test that repeats first frames before model inference."""
    model.eval()
    results = []
    dataset = data_loader.dataset
    
    for i, data in enumerate(data_loader):
        with torch.no_grad():
            # ONLY CHANGE: repeat first frames in the image tensor
            data = repeat_first_frames(data)
            
            # Run inference exactly as original
            result = model(return_loss=False, rescale=True, **data)
        
        if isinstance(result, list):
            results.extend(result)
        else:
            results.append(result)
        
        # Progress logging
        if (i + 1) % 10 == 0 or i == 0:
            logging.info(f'Processed sample {i+1}/{len(dataset)} with repeated first frames')
    
    return results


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
    parser.add_argument('--output_dir', default='./nuscenes_predictions', 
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

    # Run inference with repeated first frames
    logging.info('Starting inference with repeated first frames...')
    start_time = time.time()
    
    if world_size > 1:
        # For multi-GPU, would need to modify multi_gpu_test similarly
        logging.error("Multi-GPU inference with repeated frames not implemented yet")
        return
    else:
        results = single_gpu_test_repeated_frames(model, val_loader)
    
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
