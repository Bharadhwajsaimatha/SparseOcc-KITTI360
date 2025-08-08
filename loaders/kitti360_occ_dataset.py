import os
import mmcv
import glob
import torch
import numpy as np
import pickle
from tqdm import tqdm
from mmdet.datasets import DATASETS
from mmdet3d.datasets import NuScenesDataset
from torch.utils.data import DataLoader
from models.utils import sparse2dense
from .ray_metrics import main_rayiou, main_raypq
from .ego_pose_dataset import EgoPoseDataset


@DATASETS.register_module()
class KITTI360Occ(NuScenesDataset):
    """KITTI-360 dataset for occupancy prediction."""
    
    def __init__(self, occ_gt_root, kitti360_root, inst_gt_root=None, sequence='2013_05_28_drive_0009_sync', *args, **kwargs):
        # Don't call super().__init__ directly, we need to customize initialization
        self.occ_gt_root = occ_gt_root
        self.kitti360_root = kitti360_root
        self.inst_gt_root = inst_gt_root or os.path.join(kitti360_root, 'pasco_gt', 'instance_labels_v2')
        self.sequence = sequence
        self.data_infos = self.load_kitti360_annotations()
        
        # Filter empty GT is set to False for occupancy
        self.filter_empty_gt = False
        
    def load_kitti360_annotations(self):
        """Load KITTI-360 annotation files."""
        data_infos = []
        
        # Get semantic label files
        semantic_label_dir = os.path.join(self.occ_gt_root, self.sequence)
        instance_label_dir = os.path.join(self.inst_gt_root, self.sequence)
        
        if not os.path.exists(semantic_label_dir):
            raise FileNotFoundError(f"Semantic label path not found: {semantic_label_dir}")
            
        # Get all semantic label files
        semantic_files = sorted(glob.glob(os.path.join(semantic_label_dir, '*.npy')))
        
        for sem_file in semantic_files:
            frame_name = os.path.basename(sem_file).replace('.npy', '')
            frame_id = frame_name.split('_')[0]  # Extract frame number from 000000_1_1
            
            # Check if corresponding image exists
            img_file = os.path.join(self.kitti360_root, 'data_2d_raw', self.sequence, 
                                  'image_00', 'data_rect', f'{frame_id}.png')
            
            if os.path.exists(img_file):
                # Check for instance labels
                inst_file = os.path.join(instance_label_dir, f'{frame_name}.pkl')
                
                info = {
                    'token': frame_name,
                    'scene_name': self.sequence,
                    'timestamp': int(frame_id),  # Use frame ID as timestamp
                    'cams': {
                        'CAM_00': {
                            'data_path': img_file,
                            'timestamp': int(frame_id),
                            'cam_intrinsic': self.get_camera_intrinsic(),
                            'sensor2lidar_rotation': np.eye(3),  # Identity for now
                            'sensor2lidar_translation': np.zeros(3),
                        }
                    },
                    'ego2global_translation': np.zeros(3),
                    'ego2global_rotation': [1.0, 0.0, 0.0, 0.0],  # quaternion
                    'lidar2ego_translation': np.zeros(3),
                    'lidar2ego_rotation': [1.0, 0.0, 0.0, 0.0],  # quaternion
                    'semantic_path': sem_file,
                    'instance_path': inst_file if os.path.exists(inst_file) else None,
                }
                data_infos.append(info)
                    
        print(f"Loaded {len(data_infos)} samples from KITTI-360 sequence {self.sequence}")
        return data_infos
    
    def get_camera_intrinsic(self):
        """Get KITTI-360 camera intrinsic parameters."""
        # These are typical KITTI-360 camera parameters for image_00
        # You should load these from the actual calibration files if available
        return np.array([
            [552.554261, 0.0, 682.049453],
            [0.0, 552.554261, 238.769549], 
            [0.0, 0.0, 1.0]
        ])
    
    def get_data_info(self, index):
        """Get data info for a specific index."""
        info = self.data_infos[index]
        
        # Basic info
        input_dict = dict(
            sample_idx=info['token'],
            timestamp=info['timestamp'] / 1e6,
            ego2global_translation=info['ego2global_translation'],
            ego2global_rotation=info['ego2global_rotation'],
            lidar2ego_translation=info['lidar2ego_translation'],
            lidar2ego_rotation=info['lidar2ego_rotation'],
        )
        
        # Since KITTI-360 doesn't have multi-sweep data like nuScenes, 
        # we'll use empty sweeps
        input_dict['sweeps'] = {'prev': [], 'next': []}
        
        # Add ego2lidar transformation
        ego2lidar = np.eye(4)  # Identity matrix for now
        input_dict['ego2lidar'] = [ego2lidar for _ in range(1)]  # Single camera
        
        # Set occupancy ground truth paths
        input_dict['semantic_path'] = info['semantic_path']
        input_dict['instance_path'] = info['instance_path']
        
        # Camera information (single camera for KITTI-360)
        img_paths = []
        img_timestamps = []
        lidar2img_rts = []
        
        cam_info = info['cams']['CAM_00']
        img_paths.append(os.path.relpath(cam_info['data_path']))
        img_timestamps.append(cam_info['timestamp'] / 1e6)
        
        # Camera to LiDAR transformation (identity for now)
        lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
        lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
        
        lidar2cam_rt = np.eye(4)
        lidar2cam_rt[:3, :3] = lidar2cam_r.T
        lidar2cam_rt[3, :3] = -lidar2cam_t
        
        intrinsic = cam_info['cam_intrinsic']
        viewpad = np.eye(4)
        viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
        lidar2img_rt = (viewpad @ lidar2cam_rt.T)
        lidar2img_rts.append(lidar2img_rt)
        
        input_dict.update(dict(
            img_filename=img_paths,
            img_timestamp=img_timestamps,
            lidar2img=lidar2img_rts,
        ))
        
        return input_dict
    
    def load_occupancy_gt(self, semantic_path, instance_path=None):
        """Load occupancy ground truth from files."""
        # Load semantic labels
        semantics = np.load(semantic_path).astype(np.uint8)
        
        # Load instance labels if available
        instances = np.zeros_like(semantics, dtype=np.uint16)
        if instance_path and os.path.exists(instance_path):
            try:
                with open(instance_path, 'rb') as f:
                    inst_data = pickle.load(f)
                
                if isinstance(inst_data, dict):
                    if 'instance_labels' in inst_data:
                        instances = inst_data['instance_labels'].astype(np.uint16)
                    elif 'instances' in inst_data:
                        instances = inst_data['instances'].astype(np.uint16)
                    else:
                        print(f"No instance_labels found in {instance_path}, keys: {list(inst_data.keys())}")
                elif isinstance(inst_data, np.ndarray):
                    instances = inst_data.astype(np.uint16)
                else:
                    print(f"Unknown instance format in {instance_path}: {type(inst_data)}")
                    
            except Exception as e:
                print(f"Error loading instance labels from {instance_path}: {e}")
            
        return {
            'semantics': semantics,
            'instances': instances
        }
    
    def evaluate(self, occ_results, runner=None, show_dir=None, **eval_kwargs):
        """Evaluate occupancy prediction results."""
        print('\nStarting KITTI-360 Evaluation...')
        
        occ_gts, occ_preds, inst_gts, inst_preds, lidar_origins = [], [], [], [], []
        
        for i, occ_pred in enumerate(tqdm(occ_results)):
            info = self.data_infos[i]
            
            # Load ground truth
            gt_data = self.load_occupancy_gt(info['semantic_path'], info['instance_path'])
            gt_semantics = gt_data['semantics']
            gt_instances = gt_data['instances']
            
            # Process predictions (similar to nuScenes evaluation)
            sem_pred = torch.from_numpy(occ_pred['sem_pred'])
            occ_loc = torch.from_numpy(occ_pred['occ_loc'].astype(np.int64))
            
            # Convert sparse to dense
            occ_size = list(gt_semantics.shape)
            free_id = 0  # Assuming 0 is free space
            sem_pred, _ = sparse2dense(occ_loc, sem_pred, dense_shape=occ_size, empty_value=free_id)
            sem_pred = sem_pred.squeeze(0).numpy()
            
            # Handle instance predictions if available
            if 'pano_inst' in occ_pred and occ_pred['pano_inst'] is not None:
                pano_inst = torch.from_numpy(occ_pred['pano_inst'])
                pano_inst, _ = sparse2dense(occ_loc, pano_inst, dense_shape=occ_size, empty_value=0)
                pano_inst = pano_inst.squeeze(0).numpy()
                inst_preds.append(pano_inst)
                inst_gts.append(gt_instances)
            
            # Use identity origin for now (you may need to adjust this)
            lidar_origins.append(np.array([0.0, 0.0, 0.0]))
            occ_gts.append(gt_semantics)
            occ_preds.append(sem_pred)
        
        # Run evaluation metrics
        # You'll need to define appropriate class names for KITTI-360
        kitti360_class_names = [
            'free', 'building', 'fence', 'other', 'pedestrian', 'pole', 
            'road_line', 'road', 'sidewalk', 'vegetation', 'vehicle', 
            'wall', 'traffic_sign', 'terrain'
        ]
        
        if len(inst_preds) > 0:
            results = main_raypq(occ_preds, occ_gts, inst_preds, inst_gts, 
                               lidar_origins, occ_class_names=kitti360_class_names)
            results.update(main_rayiou(occ_preds, occ_gts, lidar_origins, 
                                     occ_class_names=kitti360_class_names))
            return results
        else:
            return main_rayiou(occ_preds, occ_gts, lidar_origins, 
                             occ_class_names=kitti360_class_names)
    
    def format_results(self, occ_results, submission_prefix, **kwargs):
        """Format results for submission."""
        if submission_prefix is not None:
            mmcv.mkdir_or_exist(submission_prefix)
        
        for index, occ_pred in enumerate(tqdm(occ_results)):
            info = self.data_infos[index]
            frame_id = info['token']
            save_path = os.path.join(submission_prefix, f'{frame_id}.npz')
            
            # Save in SSCBench format
            save_data = {}
            if 'sem_pred' in occ_pred:
                save_data['semantics'] = occ_pred['sem_pred'].astype(np.uint8)
            if 'pano_inst' in occ_pred and occ_pred['pano_inst'] is not None:
                save_data['instances'] = occ_pred['pano_inst'].astype(np.uint16)
                
            np.savez_compressed(save_path, **save_data)
        
        print('\nFinished formatting results.')
