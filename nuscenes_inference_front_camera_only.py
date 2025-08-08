#!/usr/bin/env python3
"""
Inference-only script for nuScenes dataset with front camera only - sets other cameras to black
This version modifies the input to use only CAM_FRONT and zeroes out the other 5 cameras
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


def modify_data_for_front_camera_only(data):
    """
    Modify the input data to use only the front camera and set other cameras to black.
    Expected input shape: [batch_size, 6, 3, 256, 704] where 6 represents the cameras.
    Camera order is typically: [CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_FRONT_LEFT]
    """
    if 'img' not in data:
        logging.warning("No 'img' key found in data")
        return data
    
    img_container = data['img']
    if not hasattr(img_container, 'data') or len(img_container.data) == 0:
        logging.warning("Image container has no data")
        return data
    
    # Get the image tensor
    img_tensor = img_container.data[0]  # Get first (and likely only) batch
    original_shape = img_tensor.shape
    logging.info(f"Original image tensor shape: {original_shape}")
    
    # Expected shape: [batch_size, 6_cameras, 3_channels, height, width]
    if len(original_shape) == 4 and original_shape[0] == 6:
        # Shape is [6, 3, 256, 704] - need to add batch dimension conceptually
        batch_size = 1
        num_cameras = original_shape[0]
        channels = original_shape[1]
        height = original_shape[2]
        width = original_shape[3]
        
        logging.info(f"Detected format: [6_cameras, 3_channels, {height}, {width}]")
        
    elif len(original_shape) == 5 and original_shape[1] == 6:
        # Shape is [batch_size, 6, 3, 256, 704]
        batch_size = original_shape[0]
        num_cameras = original_shape[1]
        channels = original_shape[2]
        height = original_shape[3]
        width = original_shape[4]
        
        logging.info(f"Detected format: [{batch_size}, 6_cameras, 3_channels, {height}, {width}]")
        
    else:
        logging.warning(f"Unexpected image tensor shape: {original_shape}. Cannot apply front-camera-only modification.")
        return data
    
    # Clone the tensor to avoid modifying the original
    modified_tensor = img_tensor.clone()
    
    # Camera order in nuScenes is typically:
    # 0: CAM_FRONT, 1: CAM_FRONT_RIGHT, 2: CAM_BACK_RIGHT, 3: CAM_BACK, 4: CAM_BACK_LEFT, 5: CAM_FRONT_LEFT
    # We want to keep CAM_FRONT (index 0) and zero out the rest (indices 1-5)
    
    if len(original_shape) == 4:  # [6, 3, H, W]
        # Zero out cameras 1-5 (keep only camera 0 = CAM_FRONT)
        modified_tensor[1:6] = 0.0
        logging.info("Set cameras 1-5 (all except CAM_FRONT) to black")
        
    elif len(original_shape) == 5:  # [batch_size, 6, 3, H, W]
        # Zero out cameras 1-5 for all batches
        modified_tensor[:, 1:6] = 0.0
        logging.info("Set cameras 1-5 (all except CAM_FRONT) to black for all batches")
    
    # Update the container with modified tensor
    img_container.data[0] = modified_tensor
    
    logging.info(f"Modified tensor shape: {modified_tensor.shape}")
    logging.info(f"Front camera (CAM_FRONT) preserved, other 5 cameras set to black")
    
    # Verify the modification
    if len(original_shape) == 4:
        front_cam_nonzero = torch.count_nonzero(modified_tensor[0])
        other_cams_nonzero = torch.count_nonzero(modified_tensor[1:6])
    else:
        front_cam_nonzero = torch.count_nonzero(modified_tensor[:, 0])
        other_cams_nonzero = torch.count_nonzero(modified_tensor[:, 1:6])
    
    logging.info(f"Front camera non-zero elements: {front_cam_nonzero}")
    logging.info(f"Other cameras non-zero elements: {other_cams_nonzero}")
    
    return data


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
    
    # Create mapping file for camera paths to output files
    mapping_file = os.path.join(output_dir, 'front_camera_mapping.txt')
    mapping_csv = os.path.join(output_dir, 'front_camera_mapping.csv')
    detailed_mapping_file = os.path.join(output_dir, 'detailed_camera_mapping.txt')
    
    with open(mapping_file, 'w') as f_txt, open(mapping_csv, 'w') as f_csv, open(detailed_mapping_file, 'w') as f_detailed:
        # Write headers
        f_txt.write("=== FRONT CAMERA ONLY INFERENCE MAPPING ===\n")
        f_txt.write("Format: output_file.pkl -> front_camera_image_path\n")
        f_txt.write("Note: Only CAM_FRONT was used, other 5 cameras were set to black\n\n")
        
        f_csv.write("Output_File,Sample_Token,Scene_Token,Timestamp,Front_Camera_Path,Processing_Mode\n")
        
        f_detailed.write("=== DETAILED CAMERA MAPPING FOR FRONT CAMERA ONLY INFERENCE ===\n")
        f_detailed.write("Shows all available camera paths, but ONLY CAM_FRONT was used for inference\n")
        f_detailed.write("Other cameras were set to black (zero values)\n\n")
        
        for i, result in enumerate(results):
            try:
                # Convert all tensors to numpy
                result_numpy = convert_to_numpy(result)
                
                # Get sample info from dataset if available
                sample_info = {}
                front_camera_path = "unknown"
                all_camera_paths = {}
                
                if hasattr(dataset, 'data_infos') and i < len(dataset.data_infos):
                    data_info = dataset.data_infos[i]
                    sample_info = {
                        'token': data_info.get('token', f'sample_{i:06d}'),
                        'scene_token': data_info.get('scene_token', 'unknown'),
                        'timestamp': data_info.get('timestamp', time.time()),
                    }
                    
                    # Extract all camera paths if available
                    if 'cams' in data_info:
                        camera_names = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 
                                       'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT']
                        
                        for cam_name in camera_names:
                            if cam_name in data_info['cams']:
                                cam_info = data_info['cams'][cam_name]
                                if 'data_path' in cam_info:
                                    all_camera_paths[cam_name] = cam_info['data_path']
                                elif 'filename' in cam_info:
                                    all_camera_paths[cam_name] = cam_info['filename']
                        
                        # Get front camera path specifically
                        front_camera_path = all_camera_paths.get('CAM_FRONT', 'unknown')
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
                    'processing_mode': 'front_camera_only',  # Mark this as front-camera-only prediction
                    'front_camera_path': front_camera_path,  # Store the front camera path
                    'all_camera_paths': all_camera_paths,  # Store all camera paths for reference
                    **sample_info,
                    'inference_timestamp': time.time(),
                }
                
                # Add all prediction results
                for key, value in result_numpy.items():
                    if value is not None:
                        output_dict[key] = value
                
                # Save as pickle file
                pkl_filename = f"nuscenes_pred_{i:06d}.pkl"
                pkl_path = os.path.join(output_dir, pkl_filename)
                with open(pkl_path, 'wb') as f:
                    pickle.dump(output_dict, f)
                
                # Write to mapping files
                f_txt.write(f"{pkl_filename} -> {front_camera_path}\n")
                f_txt.write(f"  Token: {sample_info['token']}\n")
                f_txt.write(f"  Scene: {sample_info['scene_token']}\n")
                f_txt.write(f"  Timestamp: {sample_info['timestamp']}\n\n")
                
                f_csv.write(f"{pkl_filename},{sample_info['token']},{sample_info['scene_token']},{sample_info['timestamp']},{front_camera_path},front_camera_only\n")
                
                # Write detailed mapping
                f_detailed.write(f"[{i+1}] {pkl_filename}\n")
                f_detailed.write(f"Token: {sample_info['token']}\n")
                f_detailed.write(f"Scene: {sample_info['scene_token']}\n")
                f_detailed.write(f"Timestamp: {sample_info['timestamp']}\n")
                f_detailed.write(f"USED CAMERA (CAM_FRONT): {front_camera_path}\n")
                f_detailed.write("UNUSED CAMERAS (set to black):\n")
                for cam_name in ['CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT']:
                    cam_path = all_camera_paths.get(cam_name, 'unknown')
                    f_detailed.write(f"  {cam_name}: {cam_path}\n")
                f_detailed.write("\n" + "-" * 80 + "\n\n")
                
                if (i + 1) % 50 == 0:
                    logging.info(f'Saved {i + 1} predictions...')
                    
            except Exception as e:
                logging.error(f'Failed to save prediction {i}: {e}')
                continue
    
    logging.info(f'All predictions saved to {output_dir}')
    logging.info(f'Mapping files created:')
    logging.info(f'  - Simple mapping: {mapping_file}')
    logging.info(f'  - CSV format: {mapping_csv}')
    logging.info(f'  - Detailed mapping: {detailed_mapping_file}')
    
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


class FrontCameraOnlyTestRunner:
    """Custom test runner that modifies input data to use only front camera"""
    
    def __init__(self, model):
        self.model = model
    
    def __call__(self, data_loader):
        """Run inference with front camera only modification"""
        results = []
        
        for i, data in enumerate(data_loader):
            # Modify data to use only front camera
            modified_data = modify_data_for_front_camera_only(data)
            
            # Run inference
            with torch.no_grad():
                result = self.model(return_loss=False, rescale=True, **modified_data)
            
            results.extend(result)
            
            if (i + 1) % 10 == 0:
                logging.info(f'Processed {i + 1} batches...')
        
        return results


def main():
    parser = argparse.ArgumentParser(description='nuScenes inference with front camera only - other cameras set to black')
    parser.add_argument('--config', required=True, help='Config file path')
    parser.add_argument('--weights', required=True, help='Checkpoint file path')
    parser.add_argument('--output_dir', default='output_preds/nuscenes_front_camera_only', 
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

    logging.info('=== nuScenes Front Camera Only Inference ===')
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
    logging.info('Starting front camera only inference...')
    start_time = time.time()
    
    # Debug: Check the first batch to see actual tensor shapes
    logging.info('=== DEBUG: Checking first batch tensor shapes ===')
    for i, data in enumerate(val_loader):
        if i == 0:  # Only check first batch
            logging.info(f'Data keys: {list(data.keys())}')
            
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
                        
                        # Show before modification stats
                        logging.info(f'Before modification - Non-zero elements: {torch.count_nonzero(img_tensor)}')
                        
                        # Apply front camera only modification to see the effect
                        test_data = modify_data_for_front_camera_only(data)
                        
                        # Show after modification stats
                        modified_tensor = test_data['img'].data[0]
                        logging.info(f'After modification - Non-zero elements: {torch.count_nonzero(modified_tensor)}')
            
        break  # Only check first batch
    
    logging.info('=== End DEBUG section ===')
    
    # Use custom test runner for front camera only processing
    if world_size > 1:
        logging.warning("Multi-GPU inference with front camera modification not implemented. Using single GPU.")
        results = FrontCameraOnlyTestRunner(model)(val_loader)
    else:
        results = FrontCameraOnlyTestRunner(model)(val_loader)
    
    inference_time = time.time() - start_time
    logging.info(f'Front camera only inference completed in {inference_time:.2f} seconds')
    logging.info(f'Generated {len(results)} predictions')

    # Save predictions instead of evaluating
    if local_rank == 0:
        save_predictions(val_dataset, results, args.output_dir)
        
        logging.info('=== nuScenes Front Camera Only Inference Complete ===')
        logging.info(f'Predictions saved to: {args.output_dir}')
        logging.info(f'Total samples processed: {len(results)}')
        logging.info('Note: Only CAM_FRONT was used, other 5 cameras were set to black')
        if len(results) > 0:
            avg_time = inference_time / len(results)
            logging.info(f'Average inference time: {avg_time:.4f}s per sample')


if __name__ == '__main__':
    main()
