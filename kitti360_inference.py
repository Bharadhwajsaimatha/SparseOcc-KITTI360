import os
import glob
import cv2
import torch
import numpy as np
import argparse
import logging
import importlib
import pickle
import time
from tqdm import tqdm
import traceback
from mmcv import Config
from mmdet3d.models import build_model
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel

# Import custom models to register them
import models


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )


def load_and_preprocess_kitti360_image(img_path, target_size=(704, 256)):
    """Load and preprocess KITTI-360 image for SparseOcc model"""
    try:
        # Load image
        img = cv2.imread(img_path)
        if img is None:
            logging.error(f"Failed to load image: {img_path}")
            return None
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]
        
        # Resize to target size (W, H) = (704, 256)
        img_resized = cv2.resize(img, target_size)
        
        # Normalize using nuScenes ImageNet stats
        img_norm = img_resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_norm = (img_norm - mean) / std
        
        # Convert to tensor format [C, H, W]
        img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1)
        
        return {
            'img_tensor': img_tensor,
            'orig_shape': (orig_h, orig_w, 3),
            'img_shape': (target_size[1], target_size[0], 3),  # (H, W, C)
            'filename': os.path.basename(img_path),
            'frame_id': os.path.splitext(os.path.basename(img_path))[0]
        }
        
    except Exception as e:
        logging.error(f"Error processing image {img_path}: {e}")
        return None


def create_kitti360_camera_params():
    """Create realistic KITTI-360 camera parameters"""
    # KITTI-360 Camera 00 intrinsics (rectified)
    intrinsic = np.array([
        [552.554261, 0.0, 682.049453],  # Original cx for 1408 width
        [0.0, 552.554261, 238.769549], # Original cy for 376 height  
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)
    
    # Scale intrinsics for target resolution (704x256)
    scale_x = 704.0 / 1408.0  # 0.5
    scale_y = 256.0 / 376.0   # ~0.68
    
    intrinsic_scaled = intrinsic.copy()
    intrinsic_scaled[0, 0] *= scale_x  # fx
    intrinsic_scaled[1, 1] *= scale_y  # fy  
    intrinsic_scaled[0, 2] *= scale_x  # cx
    intrinsic_scaled[1, 2] *= scale_y  # cy
    
    # Camera extrinsics (camera 00 to vehicle coordinate system)
    extrinsic = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0], 
        [0.0, 0.0, 1.0, 1.65],  # Camera height ~1.65m
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=np.float32)
    
    return intrinsic_scaled, extrinsic


def create_sparseocc_input_multicamera(img_data):
    """Create SparseOcc input with proper multi-camera, multi-frame format"""
    
    intrinsic, extrinsic = create_kitti360_camera_params()
    img_tensor = img_data['img_tensor']  # [C, H, W]
    
    # SparseOcc expects 8 frames × 6 cameras = 48 total views
    # For KITTI-360: 1 real camera (front) + 5 black cameras
    num_frames = 8
    num_cameras = 6
    
    # Create black image with same shape as the real image
    black_img = torch.zeros_like(img_tensor)
    
    # Create camera images: front camera = real image, others = black
    camera_images = []
    for cam_idx in range(num_cameras):
        if cam_idx == 0:  # Front camera gets the real image
            camera_images.append(img_tensor)
        else:  # Other cameras get black images
            camera_images.append(black_img)
    
    # Stack cameras for one frame: [6, C, H, W]
    frame_cameras = torch.stack(camera_images, dim=0)
    
    # Repeat for all frames: [8, 6, C, H, W] -> [48, C, H, W]
    all_views = frame_cameras.unsqueeze(0).repeat(num_frames, 1, 1, 1, 1)
    all_views = all_views.view(num_frames * num_cameras, *img_tensor.shape)
    
    # Reshape to batch format [1, 48, C, H, W]
    batch_img = all_views.unsqueeze(0)
    
    # Create camera matrices for 6 cameras (simulating nuScenes camera setup)
    camera_angles = [0, 60, 120, 180, 240, 300]  # 6 cameras around vehicle
    lidar2img_matrices = []
    
    for angle in camera_angles:
        # Rotate camera extrinsics around z-axis
        angle_rad = np.radians(angle)
        rotation = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0, 0],
            [np.sin(angle_rad), np.cos(angle_rad), 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        rotated_extrinsic = rotation @ extrinsic
        
        # Create projection matrix
        viewpad = np.eye(4, dtype=np.float32)
        viewpad[:3, :3] = intrinsic
        cam2img = viewpad
        
        # Chain transformations: lidar -> camera -> image
        lidar2cam = np.linalg.inv(rotated_extrinsic)
        lidar2img = cam2img @ lidar2cam
        lidar2img_matrices.append(lidar2img)
    
    # Repeat lidar2img for all frames (8 frames × 6 cameras = 48 total)
    all_lidar2img = []
    for frame_idx in range(num_frames):
        all_lidar2img.extend(lidar2img_matrices)
    
    # Create img_metas with SINGLE batch element containing all frame/camera info
    # This is the format expected by SparseOcc (batch_size = 1)
    img_metas = [{
        'ori_shape': [img_data['orig_shape']] * (num_frames * num_cameras),  # 48 views
        'img_shape': [img_data['img_shape']] * (num_frames * num_cameras),   # 48 views
        'pad_shape': [img_data['img_shape']] * (num_frames * num_cameras),   # 48 views
        'filename': [img_data['filename']] * (num_frames * num_cameras),     # 48 filenames
        'img_timestamp': [float(i // num_cameras) for i in range(num_frames * num_cameras)],  # Frame timestamps
        'lidar2img': all_lidar2img,  # 48 matrices
        'ego2lidar': np.eye(4, dtype=np.float32),
        'frame_id': img_data['frame_id']
    }]
    
    return {
        'img': batch_img,
        'img_metas': img_metas
    }


def run_sparseocc_inference(model, img_path, debug=False):
    """Run SparseOcc inference on KITTI-360 image"""
    
    # Load and preprocess image
    img_data = load_and_preprocess_kitti360_image(img_path)
    if img_data is None:
        return None, None
    
    # Create model input
    model_input = create_sparseocc_input_multicamera(img_data)
    
    # Move to GPU
    for key in model_input:
        if isinstance(model_input[key], torch.Tensor):
            model_input[key] = model_input[key].cuda()
    
    # Run inference
    with torch.no_grad():
        try:
            if debug:
                logging.info(f"Processing: {img_data['filename']}")
                logging.info(f"Input img shape: {model_input['img'].shape}")
                logging.info(f"Input img_metas length: {len(model_input['img_metas'])}")
                if model_input['img_metas']:
                    logging.info(f"img_metas[0] keys: {list(model_input['img_metas'][0].keys())}")
            
            # Run model inference
            start_time = time.time()
            results = model(return_loss=False, **model_input)
            inference_time = time.time() - start_time
            
            if debug:
                logging.info(f"Inference time: {inference_time:.4f}s")
                logging.info(f"Results type: {type(results)}")
                if isinstance(results, list) and len(results) > 0:
                    logging.info(f"Result keys: {list(results[0].keys())}")
            
            # Extract the first result (single image)
            if isinstance(results, list) and len(results) > 0:
                result = results[0]
            elif isinstance(results, dict):
                result = results
            else:
                logging.warning(f"Unexpected result type: {type(results)}")
                return None, None
            
            return result, img_data['frame_id']
                
        except Exception as e:
            logging.error(f"Inference failed for {os.path.basename(img_path)}: {str(e)}")
            if debug:
                
                logging.error(f"Traceback: {traceback.format_exc()}")
            return None, None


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


def save_result_as_pkl(result, frame_id, output_dir):
    """Save inference result in .pkl format"""
    try:
        # Convert all tensors to numpy
        result_numpy = convert_to_numpy(result)
        
        # Create output dictionary
        output_dict = {
            'frame_id': frame_id,
            'timestamp': time.time(),
        }
        
        # Add all prediction results
        for key, value in result_numpy.items():
            if value is not None:
                output_dict[key] = value
        
        # Save as pickle file
        pkl_path = os.path.join(output_dir, f"{frame_id}.pkl")
        with open(pkl_path, 'wb') as f:
            pickle.dump(output_dict, f)
        
        return pkl_path
        
    except Exception as e:
        logging.error(f"Failed to save result for {frame_id}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description='SparseOcc inference on KITTI-360')
    parser.add_argument('--config', 
                       default='configs/r50_nuimg_704x256_8f_pano_inference.py',
                       help='SparseOcc config file')
    parser.add_argument('--checkpoint', 
                       default='checkpoints/sparseocc_r50_nuimg_704x256_8f_pano_24e_v1.1.pth',
                       help='SparseOcc checkpoint file')
    parser.add_argument('--input_dir', 
                       default='/home/jovyan/sscbench_kitti360_new/sscbench-kitti/data_2d_raw/2013_05_28_drive_0009_sync/image_00/data_rect',
                       help='KITTI-360 images directory')
    parser.add_argument('--output_dir', 
                       default='output_preds/kitti360_sparseocc_predictions_new_200',
                       help='Output directory for .pkl files')
    parser.add_argument('--max_images', type=int, default=10,
                       help='Maximum number of images to process')
    parser.add_argument('--measure_time', action='store_true',
                       help='Measure inference time')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug logging')
    
    args = parser.parse_args()
    
    # Setup
    setup_logging()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load config and model
    logging.info(f"Loading SparseOcc config: {args.config}")
    cfg = Config.fromfile(args.config)
    
    logging.info(f"Building SparseOcc model: {cfg.model.type}")
    model = build_model(cfg.model)
    
    logging.info("Camera setup: 1 real front camera + 5 black cameras for multi-camera simulation")
    
    
    # Load checkpoint
    if os.path.isfile(args.checkpoint):
        logging.info(f"Loading checkpoint: {args.checkpoint}")
        load_checkpoint(model, args.checkpoint, map_location='cuda', strict=False)
    else:
        logging.error(f"Checkpoint not found: {args.checkpoint}")
        return
    
    model.cuda()
    model = MMDataParallel(model, [0])
    model.eval()
    
    # Find KITTI-360 images
    image_pattern = os.path.join(args.input_dir, "*.png")
    image_paths = sorted(glob.glob(image_pattern))
    
    if not image_paths:
        logging.error(f"No images found in: {args.input_dir}")
        return
    
    if args.max_images:
        image_paths = image_paths[:args.max_images]
    
    logging.info(f"Found {len(image_paths)} KITTI-360 images to process")
    
    # Process images
    successful = 0
    failed = 0
    total_time = 0.0
    
    for i, img_path in enumerate(tqdm(image_paths, desc="SparseOcc Inference")):
        debug = args.debug and i < 3  # Debug first 3 images
        
        start_time = time.time()
        result, frame_id = run_sparseocc_inference(model, img_path, debug=debug)
        end_time = time.time()
        
        if result is not None and frame_id is not None:
            pkl_path = save_result_as_pkl(result, frame_id, args.output_dir)
            if pkl_path:
                successful += 1
                if debug:
                    logging.info(f"Saved: {pkl_path}")
            else:
                failed += 1
        else:
            failed += 1
        
        if args.measure_time:
            total_time += (end_time - start_time)
    
    # Results
    logging.info(f"=== INFERENCE COMPLETE ===")
    logging.info(f"Successful: {successful}/{len(image_paths)}")
    logging.info(f"Failed: {failed}/{len(image_paths)}")
    logging.info(f"Results saved to: {args.output_dir}")
    
    if args.measure_time and successful > 0:
        avg_time = total_time / len(image_paths)
        logging.info(f"Average inference time: {avg_time:.4f}s per image")
    
    # Show sample outputs
    pkl_files = glob.glob(os.path.join(args.output_dir, "*.pkl"))
    if pkl_files:
        logging.info(f"Sample output files:")
        for f in sorted(pkl_files)[:3]:
            try:
                with open(f, 'rb') as file:
                    data = pickle.load(file)
                logging.info(f"  {os.path.basename(f)}: {list(data.keys())}")
                
                # Show tensor shapes for first file
                if f == sorted(pkl_files)[0]:
                    for key, value in data.items():
                        if isinstance(value, np.ndarray):
                            logging.info(f"    {key}: shape {value.shape}, dtype {value.dtype}")
            except:
                logging.info(f"  {os.path.basename(f)}: [failed to read]")


if __name__ == '__main__':
    main()
