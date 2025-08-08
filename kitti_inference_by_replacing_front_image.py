#!/usr/bin/env python3
"""
Inference script that replaces front camera with KITTI-360 images - sets other cameras to black
This version uses KITTI-360 images as the front camera input while zeroing out the other 5 cameras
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
import cv2
import numpy as np
import glob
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


def load_and_preprocess_kitti_image(image_path, target_height=256, target_width=704):
    """
    Load a KITTI-360 image and preprocess it to match nuScenes format
    Args:
        image_path: Path to KITTI-360 image
        target_height: Target height (256 for nuScenes)
        target_width: Target width (704 for nuScenes)
    Returns:
        Preprocessed image tensor [3, H, W]
    """
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get original dimensions
        orig_height, orig_width = image.shape[:2]
        
        # Calculate aspect ratio preserving resize
        aspect_ratio = orig_width / orig_height
        target_aspect_ratio = target_width / target_height
        
        if aspect_ratio > target_aspect_ratio:
            # Image is wider, fit to width
            new_width = target_width
            new_height = int(target_width / aspect_ratio)
        else:
            # Image is taller, fit to height
            new_height = target_height
            new_width = int(target_height * aspect_ratio)
        
        # Resize maintaining aspect ratio
        resized_image = cv2.resize(image, (new_width, new_height))
        
        # Create target size image with black background
        final_image = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        
        # Calculate padding 
        pad_height = target_height - new_height
        pad_width = (target_width - new_width) // 2
        
        # Place resized image in the final image
        if pad_height > 0:
            # Add padding on top
            final_image[pad_height:pad_height+new_height, pad_width:pad_width+new_width] = resized_image
        else:
            # No height padding needed
            final_image[:new_height, pad_width:pad_width+new_width] = resized_image
        
        logging.info(f"Resized {orig_width}x{orig_height} -> {new_width}x{new_height} -> {target_width}x{target_height} (top_pad={pad_height}, side_pad={pad_width})")
        
        # Convert to float and normalize to [0, 1]
        image = final_image.astype(np.float32) / 255.0
        
        # Apply nuScenes normalization (ImageNet stats)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        
        # Convert to tensor format [C, H, W]
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1))
        
        return image_tensor
        
    except Exception as e:
        logging.error(f"Failed to load KITTI image {image_path}: {e}")
        return None


def modify_data_with_kitti_front_camera(data, kitti_image_tensor):
    """
    Replace the front camera with KITTI-360 image and set other cameras to black.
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
    
    if kitti_image_tensor is None:
        logging.error("KITTI image tensor is None, cannot proceed")
        return data
    
    # Expected shape: [batch_size, 6_cameras, 3_channels, height, width]
    if len(original_shape) == 4 and original_shape[0] == 6:
        # Shape is [6, 3, 256, 704]
        batch_size = 1
        num_cameras = original_shape[0]
        channels = original_shape[1]
        height = original_shape[2]
        width = original_shape[3]
        
        logging.info(f"Detected format: [6_cameras, 3_channels, {height}, {width}]")
        
        # Create new tensor with zeros
        modified_tensor = torch.zeros_like(img_tensor)
        
        # Replace front camera (index 0) with KITTI image
        if kitti_image_tensor.shape == (channels, height, width):
            modified_tensor[0] = kitti_image_tensor.to(img_tensor.device)
            logging.info("Replaced CAM_FRONT with KITTI-360 image")
        else:
            logging.error(f"KITTI image shape {kitti_image_tensor.shape} doesn't match expected {(channels, height, width)}")
            return data
        
    elif len(original_shape) == 5 and original_shape[1] == 6:
        # Shape is [batch_size, 6, 3, 256, 704]
        batch_size = original_shape[0]
        num_cameras = original_shape[1]
        channels = original_shape[2]
        height = original_shape[3]
        width = original_shape[4]
        
        logging.info(f"Detected format: [{batch_size}, 6_cameras, 3_channels, {height}, {width}]")
        
        # Create new tensor with zeros
        modified_tensor = torch.zeros_like(img_tensor)
        
        # Replace front camera (index 0) with KITTI image for all batches
        if kitti_image_tensor.shape == (channels, height, width):
            for b in range(batch_size):
                modified_tensor[b, 0] = kitti_image_tensor.to(img_tensor.device)
            logging.info(f"Replaced CAM_FRONT with KITTI-360 image for {batch_size} batches")
        else:
            logging.error(f"KITTI image shape {kitti_image_tensor.shape} doesn't match expected {(channels, height, width)}")
            return data
        
    else:
        logging.warning(f"Unexpected image tensor shape: {original_shape}. Cannot apply KITTI front camera modification.")
        return data
    
    # Update the container with modified tensor
    img_container.data[0] = modified_tensor
    
    logging.info(f"Modified tensor shape: {modified_tensor.shape}")
    logging.info(f"Front camera replaced with KITTI-360 image, other 5 cameras set to black")
    
    # Verify the modification
    if len(original_shape) == 4:
        front_cam_nonzero = torch.count_nonzero(modified_tensor[0])
        other_cams_nonzero = torch.count_nonzero(modified_tensor[1:6])
    else:
        front_cam_nonzero = torch.count_nonzero(modified_tensor[:, 0])
        other_cams_nonzero = torch.count_nonzero(modified_tensor[:, 1:6])
    
    logging.info(f"Front camera (KITTI) non-zero elements: {front_cam_nonzero}")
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


def save_predictions(dataset, results, output_dir, kitti_image_paths):
    """Save predictions as individual .pkl files for visualization"""
    os.makedirs(output_dir, exist_ok=True)
    
    logging.info(f'Saving {len(results)} predictions to {output_dir}')
    
    # Create single mapping file
    mapping_file = os.path.join(output_dir, 'kitti_image_to_output_mapping.txt')
    
    with open(mapping_file, 'w') as f_map:
        # Write header
        f_map.write("=== KITTI-360 TO OUTPUT FILE MAPPING ===\n")
        f_map.write("Format: KITTI_Image_Path -> Output_File.pkl\n")
        f_map.write("Note: CAM_FRONT replaced with KITTI-360 image (aspect ratio preserved), other 5 cameras set to black\n\n")
        
        for i, result in enumerate(results):
            try:
                # Convert all tensors to numpy
                result_numpy = convert_to_numpy(result)
                
                # Get KITTI image path for this prediction
                kitti_image_path = kitti_image_paths[i] if i < len(kitti_image_paths) else "unknown"
                kitti_image_name = os.path.basename(kitti_image_path) if kitti_image_path != "unknown" else "unknown"
                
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
                    'processing_mode': 'kitti360_front_camera_replacement',
                    'kitti_image_path': kitti_image_path,
                    'kitti_image_name': kitti_image_name,
                    **sample_info,
                    'inference_timestamp': time.time(),
                }
                
                # Add all prediction results
                for key, value in result_numpy.items():
                    if value is not None:
                        output_dict[key] = value
                
                # Use KITTI image name (without extension) for output filename
                if kitti_image_name != "unknown":
                    base_name = os.path.splitext(kitti_image_name)[0]
                    pkl_filename = f"kitti_{base_name}.pkl"
                else:
                    pkl_filename = f"kitti_pred_{i:06d}.pkl"
                
                pkl_path = os.path.join(output_dir, pkl_filename)
                with open(pkl_path, 'wb') as f:
                    pickle.dump(output_dict, f)
                
                # Write to mapping file (simple format)
                f_map.write(f"{kitti_image_path} -> {pkl_filename}\n")
                
                if (i + 1) % 50 == 0:
                    logging.info(f'Saved {i + 1} predictions...')
                    
            except Exception as e:
                logging.error(f'Failed to save prediction {i}: {e}')
                continue
    
    logging.info(f'All predictions saved to {output_dir}')
    logging.info(f'Image-to-output mapping saved: {mapping_file}')
    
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


class KittiReplacementTestRunner:
    """Custom test runner that replaces front camera with KITTI-360 images"""
    
    def __init__(self, model, kitti_image_paths):
        self.model = model
        self.kitti_image_paths = kitti_image_paths
        self.kitti_image_index = 0
    
    def __call__(self, data_loader):
        """Run inference with KITTI-360 front camera replacement"""
        results = []
        
        for i, data in enumerate(data_loader):
            # Get current KITTI image
            if self.kitti_image_index < len(self.kitti_image_paths):
                kitti_image_path = self.kitti_image_paths[self.kitti_image_index]
                logging.info(f"Using KITTI image: {os.path.basename(kitti_image_path)}")
                
                # Load and preprocess KITTI image
                kitti_image_tensor = load_and_preprocess_kitti_image(kitti_image_path)
                
                if kitti_image_tensor is not None:
                    # Modify data to use KITTI image as front camera
                    modified_data = modify_data_with_kitti_front_camera(data, kitti_image_tensor)
                else:
                    logging.error(f"Failed to load KITTI image {kitti_image_path}, skipping...")
                    modified_data = data
                
                self.kitti_image_index += 1
            else:
                logging.warning(f"No more KITTI images available, using original data for batch {i}")
                modified_data = data
            
            # Run inference
            with torch.no_grad():
                result = self.model(return_loss=False, rescale=True, **modified_data)
            
            results.extend(result)
            
            if (i + 1) % 10 == 0:
                logging.info(f'Processed {i + 1} batches...')
        
        return results


def load_kitti_images(kitti_dir, max_images=None):
    """Load KITTI-360 image paths"""
    if not os.path.exists(kitti_dir):
        logging.error(f"KITTI directory not found: {kitti_dir}")
        return []
    
    # Common image extensions
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []
    
    for ext in extensions:
        pattern = os.path.join(kitti_dir, '**', ext)
        found_images = glob.glob(pattern, recursive=True)
        image_paths.extend(found_images)
    
    # Sort for consistent ordering
    image_paths.sort()
    
    if max_images and len(image_paths) > max_images:
        image_paths = image_paths[:max_images]
    
    logging.info(f"Found {len(image_paths)} KITTI-360 images in {kitti_dir}")
    if len(image_paths) > 0:
        logging.info(f"Sample images: {[os.path.basename(p) for p in image_paths[:3]]}")
    
    return image_paths


def main():
    parser = argparse.ArgumentParser(description='nuScenes inference with KITTI-360 front camera replacement')
    parser.add_argument('--config', required=True, help='Config file path')
    parser.add_argument('--weights', required=True, help='Checkpoint file path')
    parser.add_argument('--kitti_dir', required=True, help='Directory containing KITTI-360 images')
    parser.add_argument('--output_dir', default='output_preds/nuscenes_kitti_back_camera_aspect_ratio_maintained', 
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

    logging.info('=== nuScenes Inference with KITTI-360 Front Camera Replacement ===')
    logging.info('Using GPU: %s' % torch.cuda.get_device_name(local_rank))
    torch.cuda.set_device(local_rank)

    # Load KITTI-360 images
    logging.info(f'Loading KITTI-360 images from: {args.kitti_dir}')
    kitti_image_paths = load_kitti_images(args.kitti_dir, args.max_samples)
    
    if len(kitti_image_paths) == 0:
        logging.error("No KITTI-360 images found. Please check the directory path.")
        return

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
    
    # Limit samples based on available KITTI images or user request
    original_length = len(val_dataset)
    max_samples = min(len(kitti_image_paths), args.max_samples if args.max_samples else len(kitti_image_paths))
    
    if max_samples < original_length:
        logging.info(f'Limiting dataset to {max_samples} samples (original: {original_length}, KITTI images: {len(kitti_image_paths)})')
        val_dataset.data_infos = val_dataset.data_infos[:max_samples]
        kitti_image_paths = kitti_image_paths[:max_samples]
    
    logging.info(f'Dataset contains {len(val_dataset)} samples')
    logging.info(f'Using {len(kitti_image_paths)} KITTI-360 images')
    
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
    logging.info('Starting KITTI-360 front camera replacement inference...')
    start_time = time.time()
    
    # Debug: Check the first batch and KITTI image loading
    logging.info('=== DEBUG: Testing KITTI image loading ===')
    if len(kitti_image_paths) > 0:
        test_kitti_tensor = load_and_preprocess_kitti_image(kitti_image_paths[0])
        if test_kitti_tensor is not None:
            logging.info(f'Successfully loaded KITTI image: {os.path.basename(kitti_image_paths[0])}')
            logging.info(f'KITTI image tensor shape: {test_kitti_tensor.shape}')
            logging.info(f'KITTI image tensor dtype: {test_kitti_tensor.dtype}')
            logging.info(f'KITTI image tensor range: [{test_kitti_tensor.min():.3f}, {test_kitti_tensor.max():.3f}]')
        else:
            logging.error(f'Failed to load KITTI image: {kitti_image_paths[0]}')
    
    logging.info('=== End DEBUG section ===')
    
    # Use custom test runner for KITTI replacement processing
    if world_size > 1:
        logging.warning("Multi-GPU inference with KITTI replacement not implemented. Using single GPU.")
        results = KittiReplacementTestRunner(model, kitti_image_paths)(val_loader)
    else:
        results = KittiReplacementTestRunner(model, kitti_image_paths)(val_loader)
    
    inference_time = time.time() - start_time
    logging.info(f'KITTI-360 replacement inference completed in {inference_time:.2f} seconds')
    logging.info(f'Generated {len(results)} predictions')

    # Save predictions instead of evaluating
    if local_rank == 0:
        save_predictions(val_dataset, results, args.output_dir, kitti_image_paths)
        
        logging.info('=== nuScenes KITTI-360 Replacement Inference Complete ===')
        logging.info(f'Predictions saved to: {args.output_dir}')
        logging.info(f'Total samples processed: {len(results)}')
        logging.info('Note: CAM_FRONT replaced with KITTI-360 images, other 5 cameras set to black')
        if len(results) > 0:
            avg_time = inference_time / len(results)
            logging.info(f'Average inference time: {avg_time:.4f}s per sample')


if __name__ == '__main__':
    main()
