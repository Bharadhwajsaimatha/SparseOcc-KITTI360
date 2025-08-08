import os

_base_ = ['./r50_nuimg_704x256_8f.py']

dataset_type = 'NuSceneOcc'
dataset_root = '/home/jovyan/sscbench_kitti360_new/sscbench-kitti/'
# occ_gt_root = '/home/jovyan/sscbench_kitti360_new/sscbench-kitti/labels/'
occ_gt_root = os.path.join(dataset_root, 'pasco_gt', 'instance_labels_v2')

det_class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

occ_class_names = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation', 'free'
]

_num_frames_ = 1

model = dict(
    pts_bbox_head=dict(
        transformer=dict(
            num_frames=_num_frames_,  # Single frame for KITTI-360
        ),
        panoptic=True  # Keep panoptic prediction enabled
    )
)

ida_aug_conf = {
    'resize_lim': (0.38, 0.55),
    'final_dim': (256, 704),
    'bot_pct_lim': (0.0, 0.0),
    'rot_lim': (0.0, 0.0),
    'H': 900, 'W': 1600,
    'rand_flip': True,
}

bda_aug_conf = dict(
    rot_lim=(-22.5, 22.5),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5
)

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=False, color_type='color'),
    # No multi-sweep loading for KITTI-360 (single frame)
    dict(type='BEVAug', bda_aug_conf=bda_aug_conf, classes=det_class_names, is_train=False),
    dict(type='LoadOccGTFromFile', num_classes=len(occ_class_names), 
         inst_class_ids=[2, 3, 4, 5, 6, 7, 9, 10]),  # Keep nuScenes instance classes
    dict(type='RandomTransformImage', ida_aug_conf=ida_aug_conf, training=False),
    dict(type='DefaultFormatBundle3D', class_names=det_class_names),
    dict(type='Collect3D', keys=['img', 'voxel_semantics', 'voxel_instances', 'instance_class_ids'],
         meta_keys=('filename', 'ori_shape', 'img_shape', 'pad_shape', 'lidar2img', 'img_timestamp', 'ego2lidar'))
]

data = dict(
    workers_per_gpu=4,
    val=dict(
        type=dataset_type,
        data_root=dataset_root,
        occ_gt_root=occ_gt_root,
        # ann_file=os.path.join(dataset_root, 'pasco_gt', 'instance_labels_v2'),
        # sequence='2013_05_28_drive_0009_sync',
        pipeline=test_pipeline,
        classes=det_class_names,
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False,
            test_mode=True
        ),
    ),
    test=dict(
        type=dataset_type,
        data_root=dataset_root,
        occ_gt_root=occ_gt_root,
        ann_file=os.path.join(dataset_root, 'kitti360_nuscenes_format_infos.pkl'),
        pipeline=test_pipeline,
        classes=det_class_names,
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False,
            test_mode=True
        ),
    ),
)

eval_config = dict(interval=1)