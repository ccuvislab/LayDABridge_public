"""
Train a diffusion model on images.
"""

import argparse

import torch.distributed as dist
from omegaconf import OmegaConf

from layout_diffusion import dist_util, logger
from layout_diffusion.train_util import TrainLoop
from layout_diffusion.util import loopy
from layout_diffusion.layout_diffusion_unet import build_model
from layout_diffusion.resample import build_schedule_sampler
from layout_diffusion.dataset.data_loader import build_loaders
from layout_diffusion.respace import build_diffusion

from PIL import Image
import torch as th
import torch.nn as nn
import torchvision
from torchvision import transforms
import torch.nn.functional as F
from layout_diffusion.VGG import VGG

# 這個 transform 用於 Style-Aware loss (Gaussian Diffusion)相關的圖像
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(), # [0, 1]
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])


def get_features(image, model, layers=None):
    if layers is None:
        layers = {
            '30': 'relu4_1'
        }

    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        if name in layers:
            features[layers[name]] = x
            
    return features

def calc_mean_std_for_adain(feat, eps: float = 1e-5):
    """
    計算 AdaIN 風格損失所需的通道級均值和標準差。
    形狀: (B, C, H, W) -> (B, C)
    """
    size = feat.size()
    N, C = size[:2]

    feat_flat = feat.view(N, C, -1) 
    
    feat_mean = feat_flat.mean(dim=2).view(N, C, 1, 1)  # [B, C]
    
    feat_var = feat_flat.var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1) # [B, C]
    
    return feat_mean, feat_std

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--config_file", type=str, default='./configs/LayoutDiffusion-v1.yaml')
    known_args, unknown_args = parser.parse_known_args()

    known_args = OmegaConf.create(known_args.__dict__)
    cfg = OmegaConf.merge(OmegaConf.load(known_args.config_file), known_args)
    if unknown_args:
        unknown_args = OmegaConf.from_dotlist(unknown_args)
        cfg = OmegaConf.merge(cfg, unknown_args)
    print(OmegaConf.to_yaml(cfg))

    dist_util.setup_dist(local_rank=cfg.local_rank)
    logger.configure(dir=cfg.train.log_dir)
    logger.log('current rank == {}, total_num = {}, \n, {}'.format(dist.get_rank(), dist.get_world_size(), cfg))



    # 確保所有模型都在當前 DDP 進程的專屬 GPU 上
    current_device = dist_util.dev()

    logger.log("Loading shared auxiliary models...")
    
    # 載入 normalised vgg model (用於 Style-Aware loss)
    vgg = VGG.to(current_device)
    vgg.load_state_dict(th.load(cfg.train.vgg_model_path))
    loss_network_shared = nn.Sequential(*list(vgg.children())[:31])  # 截取到 relu4_1 層
    loss_network_shared.eval()
    for p in loss_network_shared.parameters():
        p.requires_grad_(False)

    # 載入風格圖 Tensor (用於 Style-Aware loss)
    target_style_image_path = cfg.train.style_image_path
    target_style_image = Image.open(target_style_image_path).convert("RGB")
    target_style_image_tensor_shared = transform(target_style_image).unsqueeze(0).to(current_device)

    # --- 計算風格統計量 (FN-Injection Style Stats) ---
    logger.log("Calculating style stats for AdaIN injection...")
    style_vgg_norm = target_style_image_tensor_shared
    style_features_vgg = get_features(style_vgg_norm, loss_network_shared)

    target_style_stats = {}
    style_layers_to_inject = 'relu4_1' # VGG 的 relu4_1 層對應 512 通道
    channels_key = '1024' # concat

    with th.no_grad():
        feat = style_features_vgg[style_layers_to_inject]
        mean, std = calc_mean_std_for_adain(feat) # [B, 512, 1, 1]

        if cfg.train.use_fp16:
            mean = mean.to(th.float16)
            std = std.to(th.float16)

        # concat to 1024
        mean_1024 = th.cat([mean, mean], dim=1)
        std_1024 = th.cat([std, std], dim=1)
        target_style_stats[channels_key] = (mean_1024, std_1024)

    logger.log("Style stats calculated.")
    # --------------------------------------------------------------------------


    logger.log("creating model...")
    cfg.is_training = True # 告訴model要訓練
    model = build_model(cfg)
    model.to(dist_util.dev())
    print(model)

    logger.log("creating diffusion...")
    # --------------------------------------------------------------------------
    # 【傳遞共享模型給 Diffusion】
    # --------------------------------------------------------------------------
    diffusion = build_diffusion(cfg,
                                loss_network_shared=loss_network_shared, 
                                target_style_image_tensor_shared=target_style_image_tensor_shared
                                )

    logger.log("creating schedule sampler...")
    schedule_sampler = build_schedule_sampler(cfg, diffusion)

    logger.log("creating data loader...")
    train_loader = build_loaders(cfg, mode='train')

    logger.log("training...")
    trainer = TrainLoop(
        model=model,
        diffusion=diffusion,
        schedule_sampler=schedule_sampler,
        data=loopy(train_loader),
        batch_size=cfg.data.parameters.train.batch_size,
        style_stats=target_style_stats, # 傳遞 style_stats 給 TrainLoop
        **cfg.train
    )
    trainer.run_loop()


if __name__ == "__main__":
    main()
