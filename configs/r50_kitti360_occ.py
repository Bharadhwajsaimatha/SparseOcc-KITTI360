import os
_base_ = ['./r50_nuimg_704x256_8f.py']

# KITTI-360 specific settings
dataset_type = 'KITTI360Occ'
dataset_root = '/home/jovyan/sscbench_kitti360_new/sscbench-kitti/'
occ_gt_root = '/home/jovyan/sscbench_kitti360_new/sscbench-kitti/labels/'

# KITTI-360 coordinate system and voxel settings
# Based on the actual ground truth shape: (256, 256, 32)
point_cloud_range = [-50, -25, -3.0, 50, 25, 5.0]  # Adjusted for KITTI-360
occ_size = [256, 256, 32]  # Matches ground truth voxel size

# KITTI-360 semantic classes (based on inspection of ground truth labels)
# These need to be verified against the actual SSCBench class definitions
occ_class_names = [
    'free',        # 0
    'building',    # 1
    'fence',       # 7 
    'road',        # 8
    'sidewalk',    # 9
    'vegetation',  # 10
    'vehicle',     # 11
    'terrain',     # 13
    'pole',        # 14
    'traffic_sign' # 15
    # Add more classes as needed based on ground truth inspection
]

# For KITTI-360, we typically have fewer detection classes
det_class_names = [
    'car', 'truck', 'bus', 'motorcycle', 'bicycle', 'pedestrian'
]

# Single camera setup (KITTI-360 typically uses stereo, but we'll start with mono)
_num_frames_ = 1  # No temporal data for initial setup
_num_queries_ = 100

# Update model configuration for KITTI-360
model = dict(
    pts_bbox_head=dict(
        class_names=occ_class_names,
        transformer=dict(
            num_frames=_num_frames_,
            num_classes=len(occ_class_names),
            pc_range=point_cloud_range,
            occ_size=occ_size,
        ),
        loss_cfgs=dict(
            loss_mask2former=dict(
                num_classes=len(occ_class_names),
            ),
            loss_geo_scal=dict(
                num_classes=len(occ_class_names),
            ),
            loss_sem_scal=dict(
                num_classes=len(occ_class_names),
            )
        ),
        panoptic=True  # Enable panoptic prediction
    )
)

# KITTI-360 image augmentation (adjusted for KITTI-360 image size)
ida_aug_conf = {
    'resize_lim': (0.5, 0.8),
    'final_dim': (376, 1408),  # KITTI-360 image size
    'bot_pct_lim': (0.0, 0.0),
    'rot_lim': (0.0, 0.0),
    'H': 376, 'W': 1408,
    'rand_flip': False,  # Disable for initial testing
}

# No BDA augmentation for single frame
bda_aug_conf = dict(
    rot_lim=(0.0, 0.0),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.0,
    flip_dy_ratio=0.0
)

# Training pipeline for KITTI-360
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    # No multi-sweep loading for KITTI-360 initially
    dict(type='LoadOccGTFromFile', num_classes=len(occ_class_names), 
         inst_class_ids=[4, 5, 6, 10, 16, 17]),  # Vehicle and person classes
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=True),
    dict(type='DefaultFormatBundle3D', class_names=det_class_names),
    dict(type='Collect3D', keys=['img', 'voxel_semantics', 'voxel_instances', 'instance_class_ids'],
         meta_keys=('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp', 'ego2lidar'))
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    dict(type='LoadOccGTFromFile', num_classes=len(occ_class_names),
         inst_class_ids=[4, 5, 6, 10, 16, 17]),
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=False),
    dict(type='DefaultFormatBundle3D', class_names=det_class_names),
    dict(type='Collect3D', keys=['img', 'voxel_semantics', 'voxel_instances', 'instance_class_ids'],
         meta_keys=('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp', 'ego2lidar'))
]

# Dataset configuration
data = dict(
    workers_per_gpu=4,  # Reduced for single camera
    train=dict(
        type=dataset_type,
        kitti360_root=dataset_root,
        occ_gt_root=occ_gt_root,
        inst_gt_root=os.path.join(dataset_root, 'pasco_gt', 'instance_labels_v2'),
        sequence='2013_05_28_drive_0009_sync',
        pipeline=train_pipeline,
        classes=det_class_names,
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False
        ),
        test_mode=False
    ),
    val=dict(
        type=dataset_type,
        kitti360_root=dataset_root,
        occ_gt_root=occ_gt_root,
        inst_gt_root=os.path.join(dataset_root, 'pasco_gt', 'instance_labels_v2'),
        sequence='2013_05_28_drive_0009_sync',
        pipeline=test_pipeline,
        classes=det_class_names,
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False
        ),
        test_mode=True
    ),
    test=dict(
        type=dataset_type,
        kitti360_root=dataset_root,
        occ_gt_root=occ_gt_root,
        inst_gt_root=os.path.join(dataset_root, 'pasco_gt', 'instance_labels_v2'),
        sequence='2013_05_28_drive_0009_sync',
        pipeline=test_pipeline,
        classes=det_class_names,
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False
        ),
        test_mode=True
    ),
)

# Training configuration
total_epochs = 50  # Adjust based on dataset size
batch_size = 4  # Reduce batch size for single camera

# Learning rate and optimizer (may need adjustment)
optimizer = dict(
    type='AdamW',
    lr=2e-4,  # Reduced learning rate
    paramwise_cfg=dict(
        custom_keys={
            'img_backbone': dict(lr_mult=0.1),
            'sampling_offset': dict(lr_mult=0.1),
        }),
    weight_decay=0.01
)

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=1.0 / 3,
    by_epoch=True,
    step=[35, 45],
    gamma=0.2
)

# Evaluation
eval_config = dict(interval=total_epochs)

# Load pre-trained weights (optional)
load_from = None  # You might want to use pre-trained nuScenes weights

# Checkpoint and logging
checkpoint_config = dict(interval=5, max_keep_ckpts=3)
log_config = dict(
    interval=50,
    hooks=[
        dict(type='MyTextLoggerHook', interval=50, reset_flag=True),
        dict(type='MyTensorboardLoggerHook', interval=200, reset_flag=True)
    ]
)
