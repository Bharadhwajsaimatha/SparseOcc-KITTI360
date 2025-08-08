#!/usr/bin/env python3
"""
Create symbolic links to replace nuScenes images with KITTI-360 images
This allows using the existing val.py script with KITTI-360 data
"""

import os
import glob
import pickle
import shutil
import argparse
from pathlib import Path


def resize_kitti360_images(kitti360_dir, output_dir, target_size=(1600, 900), max_images=None):
    """Resize KITTI-360 images to match nuScenes dimensions"""
    import cv2
    
    # Find all KITTI-360 images (specifically from drive_0009)
    kitti360_pattern = os.path.join(kitti360_dir, '**/*drive_0009*', '**', '*.png')
    kitti360_images = glob.glob(kitti360_pattern, recursive=True)
    
    if not kitti360_images:
        # Fallback to any PNG images
        kitti360_images = glob.glob(os.path.join(kitti360_dir, '**', '*.png'), recursive=True)
    
    # Sort and limit the number of images
    kitti360_images = sorted(kitti360_images)
    if max_images:
        kitti360_images = kitti360_images[:max_images]
        print(f"Limited to first {max_images} images")
    
    print(f"Found {len(kitti360_images)} KITTI-360 images to process")
    
    if not kitti360_images:
        print("Error: No KITTI-360 images found!")
        return []
    
    os.makedirs(output_dir, exist_ok=True)
    
    resized_images = []
    for i, img_path in enumerate(sorted(kitti360_images)):
        # Read image
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read {img_path}")
            continue
            
        # Resize to nuScenes size
        img_resized = cv2.resize(img, target_size)  # (W, H)
        
        # Create output filename with original name info
        orig_name = os.path.splitext(os.path.basename(img_path))[0]
        img_name = f"kitti360_{orig_name}.jpg"
        output_path = os.path.join(output_dir, img_name)
        
        # Save resized image
        cv2.imwrite(output_path, img_resized)
        resized_images.append(output_path)
        
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1} images...")
    
    print(f"Resized {len(resized_images)} images to {output_dir}")
    return resized_images


def create_symlinks_for_scene(nuscenes_data_root, scene_name, kitti360_images, backup_dir=None, max_images=None):
    """Create symlinks to replace nuScenes scene images with KITTI-360 images"""
    
    # Find the scene directory
    scene_dir = os.path.join(nuscenes_data_root, 'samples', 'CAM_FRONT')
    
    if not os.path.exists(scene_dir):
        print(f"Warning: Scene directory not found: {scene_dir}")
        return False
    
    # Get existing nuScenes images in the scene
    existing_images = sorted(glob.glob(os.path.join(scene_dir, '*.jpg')))
    
    if len(existing_images) == 0:
        print(f"No images found in {scene_dir}")
        return False
    
    # Limit the number of images to replace if specified
    if max_images:
        existing_images = existing_images[:max_images]
        kitti360_images = kitti360_images[:max_images]
        print(f"Limiting to {max_images} images for replacement")
    
    print(f"Found {len(existing_images)} existing nuScenes images")
    print(f"Will replace with {len(kitti360_images)} KITTI-360 images")
    
    # Create backup if requested
    if backup_dir:
        os.makedirs(backup_dir, exist_ok=True)
        print(f"Creating backup in {backup_dir}")
        for img_path in existing_images:
            shutil.copy2(img_path, backup_dir)
    
    # Create symlinks
    num_links = min(len(existing_images), len(kitti360_images))
    
    for i in range(num_links):
        nuscenes_img = existing_images[i]
        kitti360_img = kitti360_images[i]
        
        # Remove existing file
        if os.path.exists(nuscenes_img):
            os.remove(nuscenes_img)
        
        # Create symlink
        os.symlink(os.path.abspath(kitti360_img), nuscenes_img)
        
        if (i + 1) % 50 == 0:
            print(f"Created {i + 1} symlinks...")
    
    print(f"Successfully created {num_links} symlinks")
    
    # Handle other camera views (create symlinks to the same KITTI-360 images)
    camera_views = ['CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
    
    for cam_view in camera_views:
        cam_dir = os.path.join(nuscenes_data_root, 'samples', cam_view)
        if os.path.exists(cam_dir):
            cam_images = sorted(glob.glob(os.path.join(cam_dir, '*.jpg')))
            if max_images:
                cam_images = cam_images[:max_images]
            
            for i, cam_img in enumerate(cam_images[:num_links]):
                kitti360_img = kitti360_images[i % len(kitti360_images)]
                
                if os.path.exists(cam_img):
                    os.remove(cam_img)
                
                os.symlink(os.path.abspath(kitti360_img), cam_img)
    
    return True


def modify_nuscenes_config_for_kitti360(original_config, output_config):
    """Modify nuScenes config to work better with KITTI-360"""
    
    # Read the original config
    with open(original_config, 'r') as f:
        config_content = f.read()
    
    # Modify for KITTI-360 (mainly just paths and some parameters)
    modified_content = config_content.replace(
        "ann_file=dataset_root + 'nuscenes_infos_val_sweep.pkl'",
        "ann_file=dataset_root + 'nuscenes_infos_val_sweep.pkl'  # Using existing nuScenes annotations"
    )
    
    # Write modified config
    with open(output_config, 'w') as f:
        f.write(modified_content)
    
    print(f"Created modified config: {output_config}")


def main():
    parser = argparse.ArgumentParser(description='Create symlinks for KITTI-360 inference using nuScenes pipeline')
    parser.add_argument('--kitti360_dir', required=True, 
                       help='Directory containing KITTI-360 images')
    parser.add_argument('--nuscenes_root', required=True,
                       help='Root directory of nuScenes dataset')
    parser.add_argument('--scene_name', default='scene-0001',
                       help='nuScenes scene to replace (default: scene-0001)')
    parser.add_argument('--output_dir', default='./kitti360_resized',
                       help='Directory to store resized KITTI-360 images')
    parser.add_argument('--backup_dir', default='./nuscenes_backup',
                       help='Directory to backup original nuScenes images')
    parser.add_argument('--config_input', default='configs/r50_nuimg_704x256_8f_pano.py',
                       help='Original nuScenes config file')
    parser.add_argument('--config_output', default='configs/r50_kitti360_symlink_inference.py',
                       help='Output config file for KITTI-360 inference')
    parser.add_argument('--max_images', type=int, default=200,
                       help='Maximum number of images to process (default: 200)')
    
    args = parser.parse_args()
    
    print("=== KITTI-360 Symlink Setup ===")
    
    # Step 1: Resize KITTI-360 images to nuScenes size
    print(f"\n1. Resizing first {args.max_images} KITTI-360 images...")
    kitti360_images = resize_kitti360_images(args.kitti360_dir, args.output_dir, max_images=args.max_images)
    
    if not kitti360_images:
        print("Error: No KITTI-360 images found or processed")
        return
    
    # Step 2: Create symlinks
    print("\n2. Creating symlinks...")
    success = create_symlinks_for_scene(
        args.nuscenes_root, 
        args.scene_name, 
        kitti360_images,
        args.backup_dir,
        args.max_images  # Limit number of images
    )
    
    if not success:
        print("Error: Failed to create symlinks")
        return
    
    # Step 3: Create modified config
    print("\n3. Creating modified config...")
    modify_nuscenes_config_for_kitti360(args.config_input, args.config_output)
    
    print("\n=== Setup Complete! ===")
    print(f"You can now run inference using:")
    print(f"python val_kitti360_inference.py --config {args.config_output} --weights <checkpoint_path> --max_samples {args.max_images}")
    print(f"\nTo restore original nuScenes images:")
    print(f"cp {args.backup_dir}/* {args.nuscenes_root}/samples/CAM_FRONT/")


if __name__ == '__main__':
    main()
