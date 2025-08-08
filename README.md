# SparseOcc

This repository is a fork of the original SparseOcc implementation by Liu et al. (MCG-NJU/Shanghai AI Lab). It adapts the model for inference on KITTI-360 imagery using nuScenes-trained checkpoints.

## This fork: nuScenes-trained model adapted for KITTI-360 (credits and changes)

This repository is an adaptation of the original SparseOcc implementation by Liu et al. (MCG-NJU/Shanghai AI Lab). The core model, training code, datasets, and metrics are authored by the original contributors and remain under the original LICENSE. Please cite their paper when using this work. My contributions focus on inference workflows to run the nuScenes-trained checkpoints on KITTI-360 imagery and to simplify exporting predictions.

What I added/modified (scripts live at repo root unless noted):
- nuScenes inference-only
  - `nuscenes_inference.py`: Run SparseOcc on nuScenes val/test and save predictions as `.pkl` without requiring occupancy GT.
  - `nuscenes_inference_front_camera_only.py`: Use only CAM_FRONT (other five cameras are set to black) to test front-view-only performance.
  - `nuscenes_inference_repeated_frames.py`: Repeat the first frame across the temporal dimension to satisfy the 8-frame input requirement when temporal sweeps are unavailable.
- KITTI-360 direct inference (no dataset conversion)
  - `kitti360_inference.py`: Single-frame KITTI-360 image → pack into 6-camera, 8-frame tensor expected by SparseOcc (1 real front camera + 5 black placeholders). Saves per-image `.pkl` predictions to `output_dir`.
  - `kitti360_inference_2_8frames_for_temporal.py`: Temporal variant that processes 8 consecutive KITTI-360 frames at a time (still 1 front camera + 5 black cameras per frame) and exports one `.pkl` per 8-frame group.
- KITTI-360 via nuScenes pipeline (symlink approach)
  - `create_kitti360_symlinks.py`: Resize KITTI-360 images and create symlinks under nuScenes `samples/*` so you can reuse the standard val/eval dataloaders.
  - `configs/r50_kitti360_symlink_inference.py`: Minor config to pair with the symlink approach (mostly path/loader settings).
- KITTI-360 using nuScenes loader but swapping images
  - `kitti_inference_by_replacing_front_image.py`: Builds a normal nuScenes val dataloader, then replaces CAM_FRONT with a KITTI-360 image at runtime, zeroing the other cameras. Writes one `.pkl` per sample plus a simple mapping file.

Notes and limitations:
- All KITTI-360 flows run the nuScenes-trained checkpoint as-is. To match SparseOcc’s 6-camera, 8-frame input shape, five cameras are intentionally set to black, and temporal dimension is synthesized when needed. This makes results qualitative and not directly comparable to nuScenes metrics.
- Intrinsics/extrinsics for KITTI-360 in the direct scripts are reasonable approximations scaled to 704×256. For best results, replace with precise calibration if available.

Quick examples (inference only):
- nuScenes (save predictions):
  - `python nuscenes_inference.py --config configs/r50_nuimg_704x256_8f_pano_inference.py --weights checkpoints/sparseocc_r50_nuimg_704x256_8f_pano_24e_v1.1.pth --output_dir nuscenes_predictions`
- nuScenes (front camera only):
  - `python nuscenes_inference_front_camera_only.py --config configs/r50_nuimg_704x256_8f_pano_inference.py --weights checkpoints/sparseocc_r50_nuimg_704x256_8f_pano_24e_v1.1.pth --output_dir output_preds/nuscenes_front_camera_only`
- KITTI-360 (single frames from a folder):
  - `python kitti360_inference.py --config configs/r50_nuimg_704x256_8f_pano_inference.py --checkpoint checkpoints/sparseocc_r50_nuimg_704x256_8f_pano_24e_v1.1.pth --input_dir <path_to_KITTI360>/image_00/data_rect --output_dir output_preds/kitti360_single`
- KITTI-360 (8-frame temporal groups):
  - `python kitti360_inference_2_8frames_for_temporal.py --config configs/r50_nuimg_704x256_8f_pano_inference.py --checkpoint checkpoints/sparseocc_r50_nuimg_704x256_8f_pano_24e_v1.1.pth --input_dir <path_to_KITTI360>/image_00/data_rect --output_dir output_preds/kitti360_8frames_temporal`
- KITTI-360 via nuScenes symlinks:
  - `python create_kitti360_symlinks.py --kitti360_dir <KITTI360_root> --nuscenes_root <nuScenes_root> --max_images 200`
  - then evaluate with the modified config: `python val.py --config configs/r50_kitti360_symlink_inference.py --weights checkpoints/sparseocc_r50_nuimg_704x256_8f_pano_24e_v1.1.pth`

Output format summary:
- Scripts write per-sample `.pkl` files under the chosen `--output_dir` (e.g., `nuscenes_predictions/`, `output_preds/kitti360_*`). Each file includes `frame_id`, a timestamp, and the model outputs (converted to numpy). The KITTI replacement script also emits a simple mapping text file listing KITTI image → output filename pairs.

### Coordinate frames: nuScenes vs KITTI-360

See `coordinate_comparison.png` for a visual reference of axis conventions used in these scripts.

- nuScenes ego frame typically follows: X forward, Y left, Z up. Camera matrices are provided per view, and SparseOcc consumes 6 views × 8 frames as a packed tensor along with `lidar2img` for each view.
- KITTI-360 camera frame (pinhole) follows the common convention: X right, Y down, Z forward. Vehicle/ego frame is often defined with X forward, Y left, Z up.
- In the direct KITTI-360 inference scripts, we:
  - Scale intrinsics to 704×256.
  - Synthesize 6 camera views by rotating the front-camera extrinsic around the vehicle Z-axis at 0/60/120/180/240/300 degrees and setting non-front images to black so the input shapes match nuScenes.
  - Build `lidar2img` as `cam2img @ inv(extrinsic)` per view and tile across 8 frames when temporal input is required.

If you replace intrinsics/extrinsics with your precise KITTI-360 calibration, ensure the `lidar2img` and `img_metas` fields remain consistent with the 6-view × 8-frame expectation.

## Highlights

**New model**:1st_place_medal:: SparseOcc initially reconstructs a sparse 3D representation from visual inputs and subsequently predicts semantic/instance occupancy from the 3D sparse representation by sparse queries.

![](assets/arch.jpg)

**New evaluation metric**:chart_with_upwards_trend:: We design a thoughtful ray-based evaluation metric, namely RayIoU, to solve the inconsistency penalty along depths raised in traditional voxel-level mIoU criteria.

![](assets/rayiou.jpg)

Some FAQs from the community about the evaluation metrics:

1. **Why does training with visible masks result in significant improvements in the old mIoU metric, but not in the new RayIoU metric?** As mentioned in the paper, when using the visible mask during training, the area behind the surface won't be supervised, so the model tends to fill this area with duplicated predictions, leading to a thicker surface. The old metric inconsistently penalizes along the depth axis when the prediction has a thick surface. Thus, this ''imporovement'' is mainly due to the vulnerability of old metric.
2. **Why SparseOcc cannot exploit the vulnerability of the old metrics?** As SparseOcc employs a fully sparse architecture, it always predicts a thin surface. Thus, there are two ways for a fair comparison: (a) use the old metric, but all methods must predict a thin surface, which implies they cannot use the visible mask during training; (b) use RayIoU, as it is more reasonable and can fairly compare thick or thin surface. Our method achieves SOTA performance on both cases.
3. **Does RayIoU overlook interior reconstruction?** Firstly, we are unable to obtain the interior occupancy ground-truth. This is because the ground-truth is derived from voxelizing LiDAR point clouds, and LiDARs are only capable of scanning the thin surface of an object. Secondly, the query ray in RayIoU can originate from any position within the scene (see the figure above). This allows it to evaluate the overall reconstruction performance, unlike depth estimation. We would like to emphasize that the evaluation logic of RayIoU aligns with the process of ground-truth generation.

If you have other questions, feel free to contact me (Haisong Liu, afterthat97@gmail.com).

## Model Zoo

These results are from our latest version, v1.1, which outperforms the results reported in the paper. Additionally, our implementation differs slightly from the original paper. If you wish to reproduce the paper exactly, please refer to the [v1.0](https://github.com/MCG-NJU/SparseOcc/tree/v1.0) tag.

| Setting  | Epochs | Training Cost | RayIoU | RayPQ | FPS | Weights |
|----------|:--------:|:-------------:|:------:|:-----:|:---:|:-------:|
| [r50_nuimg_704x256_8f](configs/r50_nuimg_704x256_8f.py) | 24 | 15h, ~12GB | 36.8 | - | 17.3 | [github](https://github.com/MCG-NJU/SparseOcc/releases/download/v1.1/sparseocc_r50_nuimg_704x256_8f_24e_v1.1.pth) |
| [r50_nuimg_704x256_8f_60e](configs/r50_nuimg_704x256_8f_60e.py) | 60 | 37h, ~12GB | 37.7 | - | 17.3 | [github](https://github.com/MCG-NJU/SparseOcc/releases/download/v1.1/sparseocc_r50_nuimg_704x256_8f_60e_v1.1.pth) |
| [r50_nuimg_704x256_8f_pano](configs/r50_nuimg_704x256_8f_pano.py) | 24 | 15h, ~12GB | 35.9 | 14.0 | 17.3 | [github](https://github.com/MCG-NJU/SparseOcc/releases/download/v1.1/sparseocc_r50_nuimg_704x256_8f_pano_24e_v1.1.pth) |

* The backbone is pretrained on [nuImages](https://download.openmmlab.com/mmdetection3d/v0.1.0_models/nuimages_semseg/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth). Download the weights to `pretrain/xxx.pth` before you start training.
* FPS is measured with Intel(R) Xeon(R) Platinum 8369B CPU and NVIDIA A100-SXM4-80GB GPU (PyTorch `fp32` backend, including data loading).
* We will release more settings in the future.

## Environment

> The requirements are the same as those of [SparseBEV](https://github.com/MCG-NJU/SparseBEV).

Install PyTorch 2.0 + CUDA 11.8:

```
conda create -n sparseocc python=3.8
conda activate sparseocc
conda install pytorch==2.0.0 torchvision==0.15.0 pytorch-cuda=11.8 -c pytorch -c nvidia
```

Install other dependencies:

```
pip install openmim
mim install mmcv-full==1.6.0
mim install mmdet==2.28.2
mim install mmsegmentation==0.30.0
mim install mmdet3d==1.0.0rc6
pip install setuptools==59.5.0
pip install numpy==1.23.5
```

Install turbojpeg and pillow-simd to speed up data loading (optional but important):

```
sudo apt-get update
sudo apt-get install -y libturbojpeg
pip install pyturbojpeg
pip uninstall pillow
pip install pillow-simd==9.0.0.post1
```

Compile CUDA extensions:

```
cd models/csrc
python setup.py build_ext --inplace
```

## Prepare Dataset

> The first two steps are the same as those of [SparseBEV](https://github.com/MCG-NJU/SparseBEV).

1. Download nuScenes from [https://www.nuscenes.org/nuscenes](https://www.nuscenes.org/nuscenes), put it to `data/nuscenes` and preprocess it with [mmdetection3d](https://github.com/open-mmlab/mmdetection3d/tree/v1.0.0rc6).

2. Download the generated info file from [gdrive](https://drive.google.com/file/d/1uyoUuSRIVScrm_CUpge6V_UzwDT61ODO/view?usp=sharing) and unzip it. These `*.pkl` files can also be generated with our script: `gen_sweep_info.py`.

3. Download Occ3D-nuScenes occupancy GT from [gdrive](https://drive.google.com/file/d/1kiXVNSEi3UrNERPMz_CfiJXKkgts_5dY/view?usp=drive_link), unzip it, and save it to `data/nuscenes/occ3d`.

4. Folder structure:

```
data/nuscenes
├── maps
├── nuscenes_infos_test_sweep.pkl
├── nuscenes_infos_train_sweep.pkl
├── nuscenes_infos_val_sweep.pkl
├── samples
├── sweeps
├── v1.0-test
└── v1.0-trainval
└── occ3d
    ├── scene-0001
    │   ├── 0037a705a2e04559b1bba6c01beca1cf
    │   │   └── labels.npz
    │   ├── 026155aa1c554e2f87914ec9ba80acae
    │   │   └── labels.npz
    ...
```

5. (Optional) Generate the panoptic occupancy ground truth with `gen_instance_info.py`. The panoptic version of Occ3D will be saved to `data/nuscenes/occ3d_panoptic`.

## Training

Train SparseOcc with 8 GPUs:

```
torchrun --nproc_per_node 8 train.py --config configs/sparseocc_r50_nuimg_704x256_8f.py
```

Train SparseOcc with 4 GPUs (i.e the last four GPUs):

```
export CUDA_VISIBLE_DEVICES=4,5,6,7
torchrun --nproc_per_node 4 train.py --config configs/sparseocc_r50_nuimg_704x256_8f.py
```

The batch size for each GPU will be scaled automatically. So there is no need to modify the `batch_size` in config files.

## Evaluation

Single-GPU evaluation:

```
export CUDA_VISIBLE_DEVICES=0
python val.py --config configs/sparseocc_r50_nuimg_704x256_8f.py --weights checkpoints/sparseocc_r50_nuimg_704x256_8f.pth
```

Multi-GPU evaluation:

```
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
torchrun --nproc_per_node 8 val.py --config configs/sparseocc_r50_nuimg_704x256_8f.py --weights checkpoints/sparseocc_r50_nuimg_704x256_8f.pth
```

## Standalone Evaluation

If you want to evaluate your own model using RayIoU, please follow the steps below:

1. Save the predictions (shape=`[200x200x16]`, dtype=`np.uint8`) with the compressed `npz` format. For example:

```
save_path = os.path.join(save_dir, sample_token + '.npz')
np.savez_compressed(save_path, pred=sem_pred)
``` 

2. The filename for each sample is `sample_token.npz`,  for example:

```
prediction/your_model
├── 000681a060c04755a1537cf83b53ba57.npz
├── 000868a72138448191b4092f75ed7776.npz
├── 0017c2623c914571a1ff2a37f034ffd7.npz
├── ...
```

3. Run `ray_metrics.py` to evaluate on the RayIoU:

```
python ray_metrics.py --pred-dir prediction/your_model
```

## Timing

FPS is measured with a single GPU:

```
export CUDA_VISIBLE_DEVICES=0
python timing.py --config configs/sparseocc_r50_nuimg_704x256_8f.py --weights checkpoints/sparseocc_r50_nuimg_704x256_8f.pth
```

## Acknowledgements

Many thanks to these excellent open-source projects:

* [MaskFormer](https://github.com/facebookresearch/MaskFormer)
* [NeuralRecon](https://github.com/zju3dv/NeuralRecon)
* [4D-Occ](https://github.com/tarashakhurana/4d-occ-forecasting)
* [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)
