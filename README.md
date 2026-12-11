<div align="center">

<h1>LayDABridge: Layout-Controllable Target-Style Diffusion<br>for Long-Tailed Domain Adaptive Object Detection</h1>

**Yao-Tsung Huang · Yu-Wei Ni · Hsuan-Yu Lin · Ping-Chang Chen · Tzu-Liang Chao · Peggy Joy Lu<sup>✉</sup>**

Department of Computer Science and Information Engineering, National Chung Cheng University, Taiwan

<sup>✉</sup> Corresponding author

<img src="https://img.shields.io/badge/WACV-2027-1f6feb" alt="WACV 2027"> <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="License: MIT"></a>
<!-- TODO: add links when available, e.g.
<a href="..."><img src="https://img.shields.io/badge/Paper-CVF-b31b1b" alt="Paper"></a>
<a href="..."><img src="https://img.shields.io/badge/arXiv-xxxx.xxxxx-b31b1b" alt="arXiv"></a>
-->

<img src="./figures/teaser.png" width="95%" alt="LayDABridge teaser">

</div>

> **TL;DR.** Rare classes in the source domain cover too few layouts, and the target domain has no boxes. LayDABridge samples rare-class layouts from a source-derived spatial prior and renders them in the target style with a layout-conditioned diffusion model, so every synthetic image comes with reliable box annotations for DAOD training.

## 📢 News

- **[2026/12]** Code is released.
- **[2026/10]** LayDABridge is accepted to **WACV 2027**.

## 📝 Abstract

Generative augmentation for Domain Adaptive Object Detection (DAOD) primarily addresses appearance shift. In long-tailed settings, however, rare categories exhibit limited layout coverage in the labeled source domain, while their target-domain spatial distributions are unavailable without bounding-box annotations. Although layout-conditioned diffusion models enable structured synthesis, incorporating target-domain style may interfere with spatial control, distorting object geometry and weakening annotation reliability. We propose LayDABridge, a layout-conditioned diffusion framework that decouples global style modulation from spatially constrained local refinement. AdaSG aligns global appearance with a target-style reference at the bottleneck, while DSA injects localized style cues under layout constraints to refine object textures without disturbing spatial structure. Without requiring target-domain bounding-box annotations, LayDABridge constructs diversified rare-class layouts from a source-derived generic spatial distribution, enabling target-style, annotation-preserving synthesis. Experiments show consistent gains under appearance- and illumination-dominant shifts (C2F and D2N), including a 15.3-point improvement in tail-category mAP on D2N, with further gains on the combined-shift C2B setting when paired with a transformer-based detector.

## 🔍 Method

<div align="center">
<img src="./figures/framework.png" width="95%" alt="LayDABridge framework">
</div>

- **Rare-Class Layout Construction** — samples diverse rare-class boxes from a generic spatial prior estimated on the source domain; no target-domain boxes are needed.
- **AdaIN-Driven Style Guidance (AdaSG)** — aligns global appearance with a single target-style reference at the U-Net bottleneck during training.
- **Dual-Guided Style Attention (DSA)** — at inference, injects CLIP style features into the object-aware cross-attention layers, refining local texture without breaking the layout.

## 🖼️ Qualitative Results

Layout-conditioned synthesis in the Foggy Cityscapes style. Green boxes are YOLO detections on the generated images. DreamBooth does not follow the layout, and Two-stage applies style transfer after generation; LayDABridge follows the layout and the target style together.

<div align="center">
<img src="./figures/qualitative_foggy.png" width="95%" alt="Qualitative comparison on Foggy Cityscapes">
</div>

## 📊 Main Results

**Image synthesis (Cityscapes style).** LayDABridge gives the best layout controllability (YOLO Score).

| Method | KID ↓ | GM ↑ | CLIP ↑ | DS ↑ | YOLO ↑ |
|:--|:--:|:--:|:--:|:--:|:--:|
| DreamBooth | **0.16** | 50.60 | **0.70** | 0.62 | 53.44 |
| Two-stage (LayoutDiffusion + NST) | 0.19 | **55.01** | 0.62 | 0.58 | 76.46 |
| ControlAug | 0.29 | 45.17 | 0.58 | **0.64** | 38.19 |
| **LayDABridge** | 0.23 | 53.34 | 0.57 | 0.59 | **83.08** |

**Domain adaptive object detection.** Each cell is mAP<sub>tail</sub> / mAP. C2F: Cityscapes → Foggy Cityscapes; D2N: BDD100K day → night; C2B: Cityscapes → BDD100K.

| Task | Detector | Baseline | + DreamBooth | + Two-stage | **+ LayDABridge** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| C2F | PT  | 14.5 / 26.9 | 22.8 / 36.1 | 19.7 / 32.7 | **28.0** / **36.8** |
| C2F | MRT | 34.7 / 44.6 | 38.7 / 45.9 | 36.7 / 45.8 | **39.7** / **46.6** |
| D2N | PT  | 6.3 / 21.5 | 15.5 / 25.2 | 18.0 / 26.5 | **21.6** / **27.2** |
| D2N | MRT | 42.7 / 47.5 | 43.0 / 46.9 | 40.5 / 46.3 | **45.2** / **48.0** |
| C2B | PT  | **15.3** / 25.0 | 8.4 / **27.6** | 12.7 / 24.5 | 14.4 / 24.5 |
| C2B | MRT | 20.8 / 33.5 | 20.9 / 33.6 | 22.0 / 34.4 | **23.9** / **34.6** |

Tail classes: motorcycle, truck, train (D2N and C2B: motorcycle and truck). See the paper for per-class results and ablations.

## 📑 Contents

- [1. Environment](#1-environment)
- [2. Installation](#2-installation)
- [3. Setup Dataset](#3-setup-dataset)
- [4. Pretrained Models](#4-pretrained-models)
- [5. Training on Image Space](#5-training-on-image-space)
- [6. Gradio WebUI Demo](#6-gradio-webui-demo-inferencing)
- [7. Usage](#7-usage)
- [8. Evaluation](#8-evaluation)
- [9. Draw Bounding Boxes](#9-draw-bboxs-for-layout-generation-image)
- [10. DA Detector Setting](#10-domain-adaptation-da-detector-setting)
- [11. Detailed DA Results](#11-domain-adaptation-da-result)
- [Citation](#citation)
- [License](#license)

## 1. Environment

### 1.1 Docker container

We recommend the NVIDIA NGC PyTorch container:

```text
nvcr.io/nvidia/pytorch:23.08-py3
```

Version `23.08` has been verified to support LayDABridge and all DA frameworks used in our experiments.

### 1.2 CUDA Version

- Recommended CUDA: `12.2` or `12.1`

### 1.3 Packages Version

- python: `3.8`
- torch: `2.1.0+cu121`
- torchvision: `0.16.0+cu121`
- transformers: `4.46.3`
- tqdm: `4.66.5`
- diffusers: `0.32.1`
- imageio: `2.35.1`
- omegaconf: `2.3.0`
- opencv-python-headless: `4.12.0.88`
- h5py: `3.11.0`
- gradio: `3.38.0`
- blobfile: `3.0.0`
- lpips
- ultralytics

## 2. Installation

### 2.1 Quick Setup (Linux)

The `setup.sh` script sets up the environment for initial setup and new container restarts.

```bash
cd LayDABridge
bash setup.sh
conda activate LayDABridge
```

### 2.2 Exact Environment Reproduction (Windows)

**Note: Before running, ensure that `Anaconda` or `Miniconda` is installed on your Windows environment**

If you want to run it on a Windows environment, you can use the provided `environment.yml` and `requirements.txt` files to recreate the environment:

```bash
cd LayDABridge
conda env create -f ./conda_env/environment.yml
conda activate LayDABridge
$env:PYTHONNOUSERSITE=1; python -m pip install -r ./conda_env/requirements.txt
$env:PYTHONNOUSERSITE=1; python -m pip install -e ./repositories/dpm_solver
$env:PYTHONNOUSERSITE=1; python -m pip install -e .
```

## 3. Setup Dataset

```bash
bash bash/download_coco.sh
```

```text
├── datasets/
│   └── coco/
│        ├── annotations/
│             ├── instances_train2017.json
│             ├── instances_val2017.json
│             ├── stuff_train2017.json
│             ├── stuff_val2017.json
│             ├── deprecated-challenge2017/
│                  ├── train-ids.txt
│                  ├── val-ids.txt
│        └── images/
│             ├── train2017/
│             ├── val2017/
```

**Note: Before training, ensure that all relative dataset paths are configured under `data` in `configs/COCO-stuff_256X256/LayoutDiffusion_large.yaml`.**

## 4. Pretrained Models

### 4.1 LayoutDiffusion (Origin)

|Dataset|Resolution|Models|
|-------|----------|------|
|COCO2017|256X256|LayoutDiffusion/COCO-stuff_256x256_LayoutDiffusion_large_ema_1150000.pt|

Download from the official [LayoutDiffusion](https://github.com/ZGCTroy/LayoutDiffusion) repository.

**Note: For all style transfer training tasks, the original LayoutDiffusion model must be used as the pretrained model.**

### 4.2 VGG

- Normalized_VGG: VGG/vgg_normalised.pth, from [pytorch-AdaIN](https://github.com/naoto0804/pytorch-AdaIN) (release assets).

### 4.3 CLIP + IP-Adapter (DSA)

|Type|Models|
|----|------|
|CLIP|CLIP/image_encoder (Folder)|
|IP-Adapter|IP-Adapter/ip-adapter_sd15.safetensors|

Both are from [h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter) on Hugging Face (`models/image_encoder/` and `models/ip-adapter_sd15.safetensors`).

```text
├── LayDABridge/
│   └──Pretrained/
│       └── LayoutDiffusion/
│           └── COCO-stuff_256x256_LayoutDiffusion_large_ema_1150000.pt
│       └── VGG/
│           └── vgg_normalised.pth
│       └── CLIP/
│           └── image_encoder/
│                 ├── config.json
│                 └── model.safetensors
│                 └── pytorch_model.bin
│       └── IP-Adapter/
│           └── ip-adapter_sd15.safetensors
```

**Note: DSA is applied only during inference and is not required during training.**


## 5. Training on Image Space

**Note: Please ensure that the relevant paths and model settings under `train` in `LayoutDiffusion_large.yaml` are properly configured before starting the training.**

### 5.1 Execute on Linux

```bash
python -m torch.distributed.launch \
       --nproc_per_node 1 \
       scripts/image_train_for_layout.py \
       --config_file ./configs/COCO-stuff_256x256/LayoutDiffusion_large.yaml
```

When using multiple GPUs for training, set `nproc_per_node` according to the number of available GPUs.

### 5.2 Execute on Windows

```powershell
$env:MASTER_ADDR="127.0.0.1"; `
$env:MASTER_PORT="45678"; ` 
$env:WORLD_SIZE="1"; ` 
$env:RANK="0"; ` 
$env:LOCAL_RANK="0"; ` 
python scripts/image_train_for_layout.py `
        --config_file ./configs/COCO-stuff_256x256/LayoutDiffusion_large.yaml
```

When using multiple GPUs for training, set `$env:WORLD_SIZE` according to the number of available GPUs.

## 6. Gradio WebUI Demo (Inferencing)

```bash
python scripts/launch_gradio_app.py  \
  --config_file configs/COCO-stuff_256x256/LayoutDiffusion_large.yaml \
  sample.pretrained_model_path=./Pretrained/LayoutDiffusion/COCO-stuff_256x256_LayoutDiffusion_large_ema_1150000.pt
```

**Note: Before starting inference, ensure that the relevant paths, model settings, and image/xml output path under the `sample` section of `LayoutDiffusion_large.yaml` are properly configured.**

### 6.1 Single Generation

To reconstruct the stylized images, use the XML files under the `Origin/Annotations` folder in the LayDABridge-generated dataset, as only these files contain both background and object layout information.

![Demo](./figures/LayDABridge_Demo.png)

### 6.2 Batch Generation

The `Input Folder Path` should also use the XML files under the `Origin/Annotations` folder to generate stylized layout images with complete background and object information.

![Demo](./figures/LayDABridge_Batch_Demo.png)

## 7. Usage

Trained LayDABridge and Two_stage checkpoints are not included in this release. Train your own models following [Section 5](#5-training-on-image-space) and place them in the directory layout below.

### 7.1 LayDABridge

|Style Transfer Tasks|Style Reference|Models|
|--------------------|---------------|------|
|Cityscapes|<img src="./DA_reference_style/Cityscapes.jpg" width="100" alt="Cityscapes">|Output/Method1/Cityscapes/ema_0.9999_0020000.pt <br> Output/Method2/Cityscapes/ema_0.9999_0020000.pt|
|Foggy|<img src="./DA_reference_style/Foggy.png" width="100" alt="Foggy">|Output/Method1/Foggy/ema_0.9999_0020000.pt <br> Output/Method2/Foggy/ema_0.9999_0020000.pt|
|BDD100K_Daytime|<img src="./DA_reference_style/BDDdaytime.jpg" width="100" alt="BDD_Daytime">|Output/Method1/BDD_Daytime/ema_0.9999_0020000.pt <br> Output/Method2/BDD_Daytime/ema_0.9999_0020000.pt|
|BDD100K_Night|<img src="./DA_reference_style/BDDnight.jpg" width="100" alt="BDD_Night">|Output/Method1/BDD_Night/ema_0.9999_0020000.pt <br> Output/Method2/BDD_Night/ema_0.9999_0020000.pt|

#### 7.1.1 Style-Aware loss (Method1)

```text
├── LayDABridge/
│   └── Output/
│       └── Method1/
│           └── BDD_Daytime/
│               └── ema_0.9999_0020000.pt
│           └── BDD_Night/
│               └── ema_0.9999_0020000.pt
│           └── Cityscapes/
│               └── ema_0.9999_0020000.pt
│           └── Foggy/
│               └── ema_0.9999_0020000.pt
```

You can generate the layout image with Method1 model like below:

```bash
python scripts/launch_gradio_app.py  \
  --config_file configs/COCO-stuff_256x256/LayoutDiffusion_large.yaml \
  sample.pretrained_model_path=./Output/Method1/Cityscapes/ema_0.9999_0020000.pt
```

#### 7.1.2 AdaSG + Style-Aware loss (Method2)

```text
├── LayDABridge/
│   └── Output/
│       └── Method2/
│           └── BDD_Daytime/
│               └── ema_0.9999_0020000.pt
│           └── BDD_Night/
│               └── ema_0.9999_0020000.pt
│           └── Cityscapes/
│               └── ema_0.9999_0020000.pt
│           └── Foggy/
│               └── ema_0.9999_0020000.pt
```

You can generate the layout image with Method2 model like below:

```bash
python scripts/launch_gradio_app.py  \
  --config_file configs/COCO-stuff_256x256/LayoutDiffusion_large.yaml \
  sample.pretrained_model_path=./Output/Method2/Cityscapes/ema_0.9999_0020000.pt
```

**Note: Since DSA is performed during inference, the Method2 model should be combined with DSA during image generation for the complete generation process. More details can see in `LayoutDiffusion_large.yaml`.**

### 7.2 Two_stage (LayoutDiffusion + NST)

**Note: If you want to use the Two_stage model in Inference, make sure the `pretrained_model_path` is set to `COCO-stuff_256x256_LayoutDiffusion_large_ema_1150000.pt`. More details can see in `LayoutDiffusion_large.yaml`.**

```bash
python scripts/launch_gradio_app.py  \
  --config_file configs/COCO-stuff_256x256/LayoutDiffusion_large.yaml \
  sample.pretrained_model_path=./Pretrained/LayoutDiffusion/COCO-stuff_256x256_LayoutDiffusion_large_ema_1150000.pt
```

```text
├── LayDABridge/
│   └── Two_stage/
│       └── BDD_Daytime/
│           └── transform_network.pth
│       └── BDD_Night/
│           └── transform_network.pth
│       └── Cityscapes/
│           └── transform_network.pth
│       └── Foggy/
│           └── transform_network.pth
```


## 8. Evaluation

````text
├── Method_3/   
│   └── Images/                             # for LayDABridge generated images
│       └── truck/
│           └── truck1_4591656.png
│           └── truck2_8672617.png
│           └── ...
│       └── motorcycle/
│           └── motorcycle1_7296546.png
│           └── motorcycle2_7296559.png
│           └── ...
│       └── train/
│           └── train1_12.png
│           └── train2_7296573.png
│           └── ...
│   └── Annotations/                        # for LayDABridge generated xml files
│       └── truck/
│           └── truck1_4591656.xml
│           └── truck2_8672617.xml
│           └── ...
│       └── motorcycle/
│           └── motorcycle1_7296546.xml
│           └── motorcycle2_7296559.xml
│           └── ...
│       └── train/
│           └── train1_12.xml
│           └── train2_7296573.xml
│           └── ...
````

### 8.1 Kernel Inception Distance (KID)

Kernel Inception Distance (KID) is evaluated against real images from the target domains of the DA tasks. For BDD100K, only images labeled with `weather: clear` in the official annotations are used. Prepare these image sets yourself from the official datasets (see [Section 10.3](#103-datasets)).

|Dataset|Weather Condition|Image Count|
|-------|-----------------|-----------|
| Cityscapes | — | 3,457 |
| Foggy_Cityscapes | — | 3,475 |
| BDD100K_Daytime |clear| 14,218 |
| BDD100K_Night |clear| 26,158 |

**Note: `--gen_folder` will automatically locate all files under the specified directory.**

```bash
python ./evaluation/KID_score/KID_score.py \
  --gen_folder "/LayDABridge/generated/images/folder" \         # can use LayDABridge or Two_stage generated images folder. e.g. "Method_3/Images" 
  --real_folder "/real/world/specific/dataset/images/folder"    # KID evaluation image sets. e.g. "KID_dataset/Cityscapes/JPEGImages"

python ./evaluation/KID_score/KID_score.py \
  --gen_folder "/DreamBooth/generated/images/folder" \          # DreamBooth generated image folder, please verify the directory structure.
  --real_folder "/real/world/specific/dataset/images/folder"    # KID evaluation image sets
```

### 8.2 Gram Matrix Score (GM)

**Note: `--gen_folder` will automatically locate all files under the specified directory.**

```bash
python ./evaluation/GM_score/GM_score.py \
  --gen_folder "/LayDABridge/generated/images/folder" \              # can use LayDABridge or Two_stage generated images folder. e.g. "Method_3/Images"
  --ref_img_path "/reference/style/image/path" \                     # only on reference style image in DA_reference_style folder. e.g. "DA_reference_style/Cityscapes.jpg"
  --mode "layout"                                                    # For LayDABridge or Two_stage

python ./evaluation/GM_score/GM_score.py \
  --gen_folder "/DreamBooth/generated/images/folder" \               # DreamBooth generated image folder, please verify the directory structure.
  --ref_img_path "/DreamBooth/training/images/folder" \              # instance images with folder
  --mode "dreambooth"                                                # For DreamBooth
```

### 8.3 CLIP Score (CLIP)

**Note: `--gen_folder` will automatically locate all files under the specified directory.**

```bash
python ./evaluation/CLIP_score/CLIP_score.py \
  --gen_folder "/LayDABridge/generated/images/folder" \              # can use LayDABridge or Two_stage generated images folder. e.g. "Method_3/Images"
  --ref_img_path "/reference/style/image/path" \                     # only on reference style image in DA_reference_style folder. e.g. "DA_reference_style/Cityscapes.jpg"
  --mode "ld"                                                        # For LayDABridge or Two_stage

python ./evaluation/CLIP_score/CLIP_score.py \
  --gen_folder "/DreamBooth/generated/images/folder" \               # DreamBooth generated image folder, please verify the directory structure.
  --ref_img_path "/DreamBooth/training/images/folder" \              # instance images with folder
  --mode "db"                                                        # For DreamBooth
```

### 8.4 Diversity Score (DS)

**Note: `--gen_folder` will automatically locate all files under the specified directory.**

```bash
python ./evaluation/Diversity_score/Diversity_score.py --gen_folder "/LayDABridge/generated/images/folder"  # can use LayDABridge or Two_stage generated images folder. e.g. "Method_3/Images"

python ./evaluation/Diversity_score/Diversity_score.py --gen_folder "/DreamBooth/generated/images/folder"   # DreamBooth generated image folder, please verify the directory structure.
```

### 8.5 YOLO Score (YOLO)

YOLO Score (YOLO) were evaluated by using YOLOv4.

**Note: `--gen_folder` and `--xml_folder` will automatically locate all files under the specified directory.**

```bash
python ./evaluation/YOLO_score/YOLO_score.py \
  --gen_folder "/LayDABridge/generated/images/folder" \           # can use LayDABridge or Two_stage generated images folder. e.g. "Method_3/Images"
  --xml_folder "/LayDABridge/generated/annotations/folder" \      # can use LayDABridge or Two_stage generated annotation folder. e.g. "Method_3/Annotations"
  --conf_thres 0.01

python ./evaluation/YOLO_score/YOLO_score.py \
  --gen_folder "/DreamBooth/generated/images/folder" \            # DreamBooth generated image folder, please verify the directory structure.
  --xml_folder "/DreamBooth/generated/annotations/folder" \       # DreamBooth generated annotation folder, please verify the directory structure.
  --conf_thres 0.01
```
### 8.6 Evaluation Results

| Method     | Style | KID ↓ | GM ↑ | CLIP ↑ | DS ↑ | YOLO ↑ |
|------------|-------|-------|------|--------|------|--------|
| LayDABridge (Method3)  | City  | 0.23  | 53.34 | 0.57   | 0.59 | 83.08  |
| LayDABridge (Method3)  | Foggy  | 0.19  | 58.52 | 0.63   | 0.54 | 86.47  |
| LayDABridge (Method3)  | BDD_Daytime  | 0.13 | 51.83 | 0.55   | 0.62 | 81.68  |
| LayDABridge (Method3)  | BDD_Night  | 0.19  | 49.94 | 0.54   | 0.61 | 72.61  |


## 9. Draw bboxs for Layout Generation Image

The bounding boxes are visualized to verify whether the object locations detected by YOLO align with or overlap the predefined layout conditions.  

Use the YOLOv8 to draw the detected bboxs.

```bash
python ./evaluation/bbox_generated_img.py --image_path "/your/generated/layout/image/path/" --output_path "/your/boxed/output/image/path/"    # --image_path "..../Images/train/train1_12.png"  --output_path "./bboxed_output.png"
```

```text
├── LayDABridge/
│   └── evaluation/
│       └── YOLO/
│           └── yolov4.cfg
│           └── yolov4.weights
│           └── yolov8n.pt
```
- `yolov4.cfg` and `yolov4.weights`: from [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) (`cfg/yolov4.cfg` and the release assets).
- `yolov8n.pt`: from [Ultralytics](https://github.com/ultralytics/ultralytics) (downloaded automatically on first use).

## 10. Domain Adaptation (DA) Detector Setting

### 10.1 ProbabilisticTeacher (PT)

```text
├── LayDABridge/
│   └── DA_tasks_setting/
│       └── PT/
│           └── configs/
│               └── final_c2b.yaml            # City to BDDdaytime
│               └── final_c2f.yaml            # City to Foggy
│               └── final_d2n.yaml            # BDDdaytime to BDDnight
│           └── datasets/
│               └── builtin.py                # Add additional LayDABridge training data path (JSON files and images).
│           └── generated_train_txt.py        # Extract image filenames and save them to a text file.
│           └── voc2coco.py                   # Convert text file with corresponding annotations or layout data into COCO-format JSON file.
```

### 10.2 Masked Retraining Teacher-Student (MRT)

```text
├── LayDABridge/
│   └── DA_tasks_setting/
│       └── MRT/
│           └── configs/
│               └── C2B
│                   └── cross_domain_mae.sh         # Second stage training
│                   └── evaluation.sh               # Final evaluation
│                   └── source_only.sh              # First stage training
│                   └── teaching.sh                 # Third stage training
│               └── C2F
│                   └── cross_domain_mae.sh
│                   └── evaluation.sh
│                   └── source_only.sh
│                   └── teaching.sh
│               └── D2N
│                   └── cross_domain_mae.sh
│                   └── evaluation.sh
│                   └── source_only.sh
│                   └── teaching.sh
│           └── datasets/
│               └── coco_style_dataset.py           # Add additional LayDABridge training data path (JSON files and images).
│           └── generated_train_txt.py              # Extract image filenames and save them to a text file.
│           └── voc2coco.py                         # Convert text file with corresponding annotations or layout data into COCO-format JSON file.
```
### 10.3 Datasets

Download the datasets from their official sources (we do not redistribute them):

- Cityscapes and Foggy Cityscapes: https://www.cityscapes-dataset.com/
- BDD100K: https://bdd-data.berkeley.edu/

Detector code: [ProbabilisticTeacher](https://github.com/hikvision-research/ProbabilisticTeacher) and [MRT](https://github.com/JeremyZhao1998/MRT-release). Copy the files in `DA_tasks_setting/` into the corresponding repository and replace every `/path/to/...` placeholder with your local paths.

### 10.4 Training JSON files

Select the generated training images and annotations, then convert them into COCO-format JSON files with `generate_train_txt.py` and `voc2coco.py`.

- PT config

```yaml
DATASETS:
  CROSS_DATASET: True
  TRAIN_LABEL: ("Cityscapes_train", "Method3_Foggy_train")
  TRAIN_UNLABEL: ("Foggy_Cityscapes_train",)
  TEST: ("Foggy_Cityscapes_all_val",)
```

- MRT config

```yaml
--source_dataset cityscapes,foggy_Method3 \
--target_dataset foggy_cityscapes \
```

**Note:**
- Before conducting DA training with LayDABridge-generated images, ensure that the detector can simultaneously load two different datasets.
- DA datasets must use the "all weather condition" in the downstream DA training.

## 11. Domain Adaptation (DA) Result

"Stylized" indicates LayDABridge was used to generate stylized images for a specific domain.  
"Supervision" indicates whether the layout information generated by LayDABridge was used as annotation data for the DA task.  
"Ablation" indicates the training configurations formed by combining the three tasks in the LayDABridge framework.

|Ablation Architecture|Labels|Method Alias|
|---------------------|------|------------|
|Training Objective (Baseline + Style-Aware)|I|Method1|
|Training Objective (Baseline + Style-Aware) + AdaSG|II|Method2|
|Training Objective (Baseline + Style-Aware) + AdaSG + DSA|III|Method3|

**Note:**
- Please use `COCOeval` to evaluate PT.

### 11.1 Ablation Training Result on PT

|Detector|Adaptation Tasks|Stylized|Supervision|Ablation|mAP_tail|mAP|
|--------|----------------|--------|-----------|--------|--------|---|
|PT|C2F|Cityscapes|V|I|**19.76**|**28.75**|
|PT|C2F|Cityscapes|V|II|**20.10**|**28.87**|
|PT|C2F|Cityscapes|V|III|**23.93**|**30.38**|
|PT|C2F|Foggy|V|I|**21.90**|**29.14**|
|PT|C2F|Foggy|V|II|**23.57**|**31.48**|
|PT|C2F|Foggy|V|III|**27.97**|**36.83**|

### 11.2 Ablation Training Result on MRT

|Detector|Adaptation Tasks|Stylized|Supervision|Ablation|mAP_tail|mAP|
|--------|----------------|--------|-----------|--------|--------|---|
|MRT|C2F|Cityscapes|V|I|**39.66**|**48.90**|
|MRT|C2F|Cityscapes|V|II|**40.50**|**49.30**|
|MRT|C2F|Cityscapes|V|III|**43.43**|**50.61**|
|MRT|C2F|Foggy|V|I|**38.03**|**46.03**|
|MRT|C2F|Foggy|V|II|**38.83**|**46.33**|
|MRT|C2F|Foggy|V|III|**39.73**|**46.55**|

### 11.3 Supervision-based strategy for placing generated images on C2F

|Detector|Adaptation Tasks|Stylized|Supervision|Ablation|mAP_tail|mAP|
|--------|----------------|--------|-----------|--------|--------|---|
|PT|C2F|Cityscapes|V|III|**23.93**|**30.38**|
|PT|C2F|Foggy|V|III|**28.0**|**36.8**|
|PT|C2F|Foggy|-|III|**26.7**|**40.2**|
|MRT|C2F|Cityscapes|V|III|**43.43**|**50.61**|
|MRT|C2F|Foggy|V|III|**39.7**|**46.6**|
|MRT|C2F|Foggy|-|III|**41.4**|**47.2**|

### 11.4 Supervision-based strategy for placing generated images on C2B

|Detector|Adaptation Tasks|Stylized|Supervision|Ablation|mAP_tail|mAP|
|--------|----------------|--------|-----------|--------|--------|---|
|PT|C2B|Cityscapes|V|III|**13.6**|**26.5**|
|PT|C2B|BDD_Daytime|V|III|**14.4**|**24.5**|
|PT|C2B|BDD_Daytime|-|III|**13.7**|**31.5**|
|MRT|C2B|Cityscapes|V|III|**24.3**|**35.0**|
|MRT|C2B|BDD_Daytime|V|III|**23.9**|**34.6**|
|MRT|C2B|BDD_Daytime|-|III|**24.7**|**34.7**|

### 11.5 DA Result on D2N (BDD_Daytime -> BDD_Night)
|Detector|Adaptation Tasks|Stylized|Supervision|Ablation|mAP_tail|mAP|
|--------|----------------|--------|-----------|--------|--------|---|
|PT|D2N|BDD_Night|V|III|**21.6**|**27.2**|
|MRT|D2N|BDD_Night|V|III|**45.2**|**48.0**|

## Acknowledgement

This work was supported by the National Science and Technology Council, Taiwan, under grant NSTC 114-2221-E-194-030-MY3. We thank NCHC and NIAR for computational and storage resources.

This code is built upon [LayoutDiffusion](https://github.com/ZGCTroy/LayoutDiffusion), [DPM-Solver](https://github.com/LuChengTHU/dpm-solver), and [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter). The DA experiments use [ProbabilisticTeacher](https://github.com/hikvision-research/ProbabilisticTeacher) and [MRT](https://github.com/JeremyZhao1998/MRT-release). We thank the authors for releasing their code.

## Citation

If you find LayDABridge useful in your research, please cite our paper:

```bibtex
@inproceedings{huang2027laydabridge,
  title     = {LayDABridge: Layout-Controllable Target-Style Diffusion for Long-Tailed Domain Adaptive Object Detection},
  author    = {Huang, Yao-Tsung and Ni, Yu-Wei and Lin, Hsuan-Yu and Chen, Ping-Chang and Chao, Tzu-Liang and Lu, Peggy Joy},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](./LICENSE). It is built upon [LayoutDiffusion](https://github.com/ZGCTroy/LayoutDiffusion) (MIT); third-party components keep their original licenses.
