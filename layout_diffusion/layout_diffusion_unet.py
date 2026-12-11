from abc import abstractmethod
import imageio
import os
import math

import numpy as np
import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from .grad_reverse import grad_reverse

from .fp16_util import convert_module_to_f16

from .nn import (
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from .util import get_obj_from_str

import torchvision.models as models
import torchvision.transforms as transforms

from layout_diffusion.CLIP_IPadapter import StyleFeatureExtractorWithIPAdapterProj
from layout_diffusion.VGG import VGG
from transformers import CLIPVisionModelWithProjection
from PIL import Image
from safetensors.torch import load_file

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
    size = feat.size()
    N, C = size[:2]
    feat_flat = feat.view(N, C, -1) 
    
    feat_mean = feat_flat.mean(dim=2).view(N, C, 1, 1)  # [B, C]
    
    feat_var = feat_flat.var(dim=2) + eps 
    feat_std = feat_var.sqrt().view(N, C, 1, 1) # [B, C]
    
    return feat_mean, feat_std

class AdaINBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, content_feat, style_mean, style_std, eps: float = 1e-5):
        c_mean = content_feat.mean(dim=(2, 3), keepdim=True)
        c_std  = content_feat.var(dim=(2, 3), unbiased=False, keepdim=True).add(eps).sqrt()

        normalized_content = (content_feat - c_mean) / c_std
        adain_output = normalized_content * style_std + style_mean
        
        return adain_output

def build_model(cfg,
                # 【接收所有共享模型參數】
                style_extractor_for_oaca=None,
                image_feat_for_oaca=None,
                ):
    layout_encoder = get_obj_from_str(cfg.model.parameters.layout_encoder.type)(
        layout_length=cfg.data.parameters.layout_length,
        num_classes_for_layout_object=cfg.data.parameters.num_classes_for_layout_object,
        mask_size_for_layout_object=cfg.data.parameters.mask_size_for_layout_object,
        **cfg.model.parameters.layout_encoder.parameters
    )

    # 如果是訓練階段，從image_train_from_layout中接收cfg.is_training=True
    is_training = getattr(cfg, 'is_training', False)
    if is_training:
        use_LayDABridge = getattr(cfg.train, 'use_LayDABridge', False)
    else:
        use_LayDABridge = getattr(cfg.sample, 'use_LayDABridge', False) if hasattr(cfg, 'sample') else False

    target_style_stats = None
    if not is_training and use_LayDABridge and hasattr(cfg, 'sample') and 'style_image_path' in cfg.sample:

        # 取得 Config 中的路徑
        clip_path = cfg.sample.clip_encoder_path
        style_path = cfg.sample.style_image_path
        vgg_path = cfg.sample.vgg_model_path

        # CLIP 特徵提取
        CLIP_MEAN = (0.48145466, 0.4578275, 0.4082107) 
        CLIP_STD = (0.26862954, 0.26130258, 0.27577711) 
        transform_clip = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(), 
                transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
        style_img = Image.open(style_path).convert("RGB")
        style_tensor = transform_clip(style_img).unsqueeze(0).to("cuda") 
        image_tensor = F.interpolate(style_tensor, size=(224, 224), mode="bilinear", align_corners=False)

        clip_encoder = CLIPVisionModelWithProjection.from_pretrained(clip_path, torch_dtype=torch.float32).to("cuda").eval()
        for p in clip_encoder.parameters():
            p.requires_grad_(False)
        with th.no_grad():
            image_feat_for_oaca = clip_encoder(image_tensor).image_embeds

        # VGG 特徵提取 (AdaIN Stats)
        vgg = VGG.to("cuda")
        vgg.load_state_dict(th.load(vgg_path))
        loss_network = nn.Sequential(*list(vgg.children())[:31]).eval()
        for p in loss_network.parameters():
            p.requires_grad_(False)

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)
        transform_vgg = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(), 
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
        style_tensor_vgg = transform_vgg(style_img).unsqueeze(0).to("cuda") 
        style_features_vgg = get_features(style_tensor_vgg, loss_network)
        
        target_style_stats = {}
        style_layers_to_inject = {'1024': 'relu4_1'} 
        with th.no_grad():
            for channels_str, layer_name in style_layers_to_inject.items():
                feat = style_features_vgg[layer_name]
                mean, std = calc_mean_std_for_adain(feat) 
                mean, std = mean.to(th.float16), std.to(th.float16)

                if channels_str == '1024': 
                    mean_1024 = th.cat([mean, mean], dim=1)
                    std_1024 = th.cat([std, std], dim=1)
                    target_style_stats['1024'] = (mean_1024, std_1024)
                else:
                    target_style_stats[channels_str] = (mean, std)

        # 釋放不需要的模型以節省 GPU 記憶體
        del clip_encoder
        del loss_network
        del vgg
        th.cuda.empty_cache()

    model_kwargs = dict(**cfg.model.parameters)
    model_kwargs.pop('layout_encoder')

    ip_adapter_path = None
    if not is_training and hasattr(cfg, 'sample') and 'ip_adapter_ckpt_path' in cfg.sample:
        ip_adapter_path = cfg.sample.ip_adapter_ckpt_path

    # 提取 DSA_beta 陣列
    dsa_beta_values = [0.8, 0.2, 0.8] # 預設值
    if not is_training and hasattr(cfg, 'sample') and 'DSA_beta' in cfg.sample:
        dsa_beta_values = cfg.sample.DSA_beta

    # 建立模型
    model = get_obj_from_str(cfg.model.type)(
        layout_encoder=layout_encoder,
        style_extractor_for_oaca=style_extractor_for_oaca,
        image_feat_for_oaca=image_feat_for_oaca,
        ip_adapter_ckpt_path=ip_adapter_path,
        is_training=is_training,
        use_LayDABridge=use_LayDABridge,
        DSA_beta=dsa_beta_values,
        **model_kwargs,
    )

    if target_style_stats is not None:
        model.target_style_stats = target_style_stats
        
    return model

class SiLU(nn.Module):  # export-friendly version of SiLU()
    @staticmethod
    def forward(x):
        return x * th.sigmoid(x)


class AttentionPool2d(nn.Module):
    """
    Adapted from CLIP: https://github.com/openai/CLIP/blob/main/clip/model.py
    """

    def __init__(
            self,
            spacial_dim: int,
            embed_dim: int,
            num_heads_channels: int,
            output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(
            th.randn(embed_dim, spacial_dim ** 2 + 1) / embed_dim ** 0.5
        )
        self.qkv_proj = conv_nd(1, embed_dim, 3 * embed_dim, 1)
        self.c_proj = conv_nd(1, embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        b, c, *_spatial = x.shape
        x = x.reshape(b, c, -1)  # NC(HW)
        x = th.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)  # NC(HW+1)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)  # NC(HW+1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]


class TimestepBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings as a second argument.
    """

    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb, cond_kwargs=None):
        extra_output = None
        for layer in self: # 遍歷Unet每一層的所有計算模組 ex. ResBlock, AttentionBlock
            if isinstance(layer, TimestepBlock): # Unet每一層都會加入global conditioning至timestep embedding中
                x = layer(x, emb) # ResBlock forward(x, emb)，return self.skip_connection(x) + h等於輸出x，x為global conditioning結果
            elif isinstance(layer, (AttentionBlock, ObjectAwareCrossAttention)):
                x, extra_output = layer(x, cond_kwargs) # ObjectAwareCrossAttention forward(x, cond_kwargs)，return output等於輸出x
            else:
                x = layer(x)
        return x, extra_output


class Upsample(nn.Module):
    """
    An upsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 upsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    A downsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. If 3D, then
                 downsampling occurs in the inner-two dimensions.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    """
    A residual block that can optionally change the number of channels.

    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial
        convolution instead of a smaller 1x1 convolution to change the
        channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
            self,
            channels,
            emb_channels,
            dropout,
            out_channels=None,
            use_conv=False,
            use_scale_shift_norm=False,
            dims=2,
            use_checkpoint=False,
            up=False,
            down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.

        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h) # h為ResBlock計算的特徵
        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.

    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
            self,
            channels,
            num_heads=1,
            num_head_channels=-1,
            use_checkpoint=False,
            encoder_channels=None,
            return_attention_embeddings=False,
            ds=None,
            resolution=None,
            type=None,
            use_positional_embedding=False
    ):
        super().__init__()
        self.type = type
        self.ds = ds
        self.resolution = resolution
        self.return_attention_embeddings = return_attention_embeddings

        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                    channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels

        self.use_positional_embedding = use_positional_embedding
        if self.use_positional_embedding:
            self.positional_embedding = nn.Parameter(th.randn(channels // self.num_heads, resolution ** 2) / channels ** 0.5)  # [C,L1]
        else:
            self.positional_embedding = None

        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)

        self.qkv = conv_nd(1, channels, channels * 3, 1)

        self.attention = QKVAttentionLegacy(self.num_heads)

        self.encoder_channels = encoder_channels
        if encoder_channels is not None:
            self.encoder_kv = conv_nd(1, encoder_channels, channels * 2, 1)

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x, cond_kwargs=None):
        '''
        :param x: (N, C, H, W)
        :param cond_kwargs['xf_out']: (N, C, L2)
        :return:
            extra_output: N x L2 x 3 x ds x ds
        '''
        extra_output = None
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)  # N x C x (HxW)

        qkv = self.qkv(self.norm(x))  # N x 3C x L1, 其中L1=H*W
        if cond_kwargs is not None and self.encoder_channels is not None:
            kv_for_encoder_out = self.encoder_kv(cond_kwargs['xf_out'])  # xf_out: (N x encoder_channels x L2) -> (N x 2C x L2), 其中L2=max_obj_num
            h = self.attention(qkv, kv_for_encoder_out, positional_embedding=self.positional_embedding)
        else:
            h = self.attention(qkv, positional_embedding=self.positional_embedding)
        h = self.proj_out(h)
        output = (x + h).reshape(b, c, *spatial)

        if self.return_attention_embeddings:
            assert cond_kwargs is not None
            if extra_output is None:
                extra_output = {}
            extra_output.update({
                'type': self.type,
                'ds': self.ds,
                'resolution': self.resolution,
                'num_heads': self.num_heads,
                'num_channels': self.channels,
                'image_query_embeddings': qkv[:, :self.channels, :].detach(),  # N x C x L1
            })
            if cond_kwargs is not None:
                extra_output.update({
                    'layout_key_embeddings': kv_for_encoder_out[:, : self.channels, :].detach()  # N x C x L2
                })

        return output, extra_output


class ObjectAwareCrossAttention(nn.Module):
    """
    An attention block that allows spatial positions to attend to each other.

    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
            self,
            channels,
            num_heads=1,
            num_head_channels=-1,
            use_checkpoint=False,
            encoder_channels=None,
            return_attention_embeddings=False,
            ds=None,
            resolution=None,
            type=None,
            use_positional_embedding=True,
            use_key_padding_mask=False,
            channels_scale_for_positional_embedding=1.0,
            norm_first=False,
            norm_for_obj_embedding=False,
            device=None,
            style_extractor_for_oaca=None,
            image_feat_for_oaca=None,
            ip_adapter_ckpt_path=None,
            is_training=False,
            use_LayDABridge=False,
            DSA_beta=[0.8, 0.2, 0.8]
    ):
        super().__init__()
        self.norm_for_obj_embedding=None
        self.norm_first = norm_first
        self.channels_scale_for_positional_embedding = channels_scale_for_positional_embedding
        self.use_key_padding_mask=use_key_padding_mask
        self.type = type
        self.ds = ds
        self.resolution = resolution
        self.return_attention_embeddings = return_attention_embeddings
        self.DSA_beta = DSA_beta

        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                    channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels

        self.use_positional_embedding = use_positional_embedding
        assert self.use_positional_embedding

        self.use_checkpoint = use_checkpoint

        self.qkv_projector = conv_nd(1, channels, 3 * channels, 1)
        self.norm_for_qkv = normalization(channels)

        if encoder_channels is not None:
            self.encoder_channels= encoder_channels
            self.layout_content_embedding_projector = conv_nd(1, encoder_channels, channels * 2, 1)
            self.layout_position_embedding_projector = conv_nd(1, encoder_channels, int(channels * self.channels_scale_for_positional_embedding), 1)
            if self.norm_first:
                if norm_for_obj_embedding:
                    self.norm_for_obj_embedding = normalization(encoder_channels)
                self.norm_for_obj_class_embedding = normalization(encoder_channels)
                self.norm_for_layout_positional_embedding = normalization(encoder_channels)
                self.norm_for_image_patch_positional_embedding = normalization(encoder_channels)
            else:
                self.norm_for_obj_class_embedding = normalization(encoder_channels)
                self.norm_for_layout_positional_embedding = normalization(int(channels * self.channels_scale_for_positional_embedding))
                self.norm_for_image_patch_positional_embedding = normalization(int(channels * self.channels_scale_for_positional_embedding))

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

        self.device = device
        if not is_training and use_LayDABridge:
            self.style_extractor = StyleFeatureExtractorWithIPAdapterProj(
                ip_adapter_ckpt_path=ip_adapter_ckpt_path, 
                device=self.device
            )
        else:
            self.style_extractor = None 
        self.image_feat = image_feat_for_oaca

    def forward(self, x, cond_kwargs):
        '''
        :param x: (N, C, H, W)
        :param cond_kwargs['xf_out']: (N, C, L2)
        :return:
            extra_output: N x L2 x 3 x ds x ds
        '''
        extra_output = None
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)  # N x C x (HxW)

        qkv = self.qkv_projector(self.norm_for_qkv(x))  # N x 3C x L1, 其中L1=H*W
        bs, C, L1, L2 = qkv.shape[0], self.channels, qkv.shape[2], cond_kwargs['obj_bbox_embedding'].shape[-1]

        # positional embedding for image patch
        if self.norm_first:
            image_patch_positional_embedding = self.norm_for_image_patch_positional_embedding(cond_kwargs['image_patch_bbox_embedding_for_resolution{}'.format(self.resolution)])  # (N, encoder_channels, L1)
            image_patch_positional_embedding = self.layout_position_embedding_projector(image_patch_positional_embedding)  # N x C * channels_scale_for_positional_embedding x L1, 其中L1=H*W
        else:
            image_patch_positional_embedding = self.layout_position_embedding_projector(
                cond_kwargs['image_patch_bbox_embedding_for_resolution{}'.format(self.resolution)]
            )  # N x C * channels_scale_for_positional_embedding x L1, 其中L1=H*W
            image_patch_positional_embedding = self.norm_for_image_patch_positional_embedding(image_patch_positional_embedding)  # (N, C * channels_scale_for_positional_embedding, L1)
        image_patch_positional_embedding = image_patch_positional_embedding.reshape(bs * self.num_heads, int(C * self.channels_scale_for_positional_embedding) // self.num_heads, L1)  # (N * num_heads, C * channels_scale_for_positional_embedding // num_heads, L1)

        # content embedding for image patch
        q_image_patch_content_embedding, k_image_patch_content_embedding, v_image_patch_content_embedding = qkv.split(C, dim=1)  # 3 x (N , C, L1)
        q_image_patch_content_embedding = q_image_patch_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L1)  # (N // num_heads, C // num_heads, L1)
        k_image_patch_content_embedding = k_image_patch_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L1)  # (N // num_heads, C // num_heads, L1)
        v_image_patch_content_embedding = v_image_patch_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L1)  # (N // num_heads, C // num_heads, L1)

        # embedding for image patch
        q_image_patch = torch.cat([q_image_patch_content_embedding, image_patch_positional_embedding], dim=1)  # (N // num_heads, (1+channels_scale_for_positional_embedding) * C // num_heads, L1)
        k_image_patch = torch.cat([k_image_patch_content_embedding, image_patch_positional_embedding], dim=1)  # (N // num_heads, (1+channels_scale_for_positional_embedding) * C // num_heads, L1)
        v_image_patch = v_image_patch_content_embedding  # (N // num_heads, C // num_heads, L1)

        # positional embedding for layout
        if self.norm_first:
            layout_positional_embedding = self.norm_for_layout_positional_embedding(cond_kwargs['obj_bbox_embedding'])  # (N, encoder_channels, L2)
            layout_positional_embedding = self.layout_position_embedding_projector(layout_positional_embedding)  # N x C*channels_scale_for_positional_embedding x L2
        else:
            layout_positional_embedding = self.layout_position_embedding_projector(cond_kwargs['obj_bbox_embedding'])  # N x C*channels_scale_for_positional_embedding x L2
            layout_positional_embedding = self.norm_for_layout_positional_embedding(layout_positional_embedding)  # (N, C * channels_scale_for_positional_embedding, L2)
        layout_positional_embedding = layout_positional_embedding.reshape(bs * self.num_heads, int(C * self.channels_scale_for_positional_embedding) // self.num_heads, L2)  # (N // num_heads, channels_scale_for_positional_embedding * C // num_heads, L2)

        # content embedding for layout
        if self.norm_for_obj_embedding is not None:
            layout_content_embedding = (self.norm_for_obj_embedding(cond_kwargs['xf_out']) + self.norm_for_obj_class_embedding(cond_kwargs['obj_class_embedding'])) / 2
        else:
            layout_content_embedding = (cond_kwargs['xf_out'] + self.norm_for_obj_class_embedding(cond_kwargs['obj_class_embedding'])) / 2
        k_layout_content_embedding, v_layout_content_embedding = self.layout_content_embedding_projector(layout_content_embedding).split(C, dim=1)  # 2 x (N x C x L2)
        k_layout_content_embedding = k_layout_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L2)  # (N // num_heads, C // num_heads, L2)
        v_layout_content_embedding = v_layout_content_embedding.reshape(bs * self.num_heads, C // self.num_heads, L2)  # (N // num_heads, C // num_heads, L2)

        # embedding for layout
        k_layout = torch.cat([k_layout_content_embedding, layout_positional_embedding], dim=1)  # (N // num_heads, (1+channels_scale_for_positional_embedding) * C // num_heads, L2)
        v_layout = v_layout_content_embedding  # (N // num_heads, C // num_heads, L2)

        #  mix embedding for cross attention
        k_mix = th.cat([k_image_patch, k_layout], dim=2)  # (N // num_heads, (1+channels_scale_for_positional_embedding) * C // num_heads, L1+L2)
        v_mix = th.cat([v_image_patch, v_layout], dim=2)  # (N // num_heads, 1 * C // num_heads, L1+L2)

        if self.use_key_padding_mask:
            key_padding_mask = torch.cat(
                [
                    torch.zeros((bs, L1), device=cond_kwargs['key_padding_mask'].device).bool(),  # (N, L1)
                    cond_kwargs['key_padding_mask']  # (N, L2)
                ],
                dim=1
            )  # (N, L1+L2)
            print(cond_kwargs['key_padding_mask'])

        scale = 1 / math.sqrt(math.sqrt(int((1+self.channels_scale_for_positional_embedding) * C) // self.num_heads))
        attn_output_weights = th.einsum(
            "bct,bcs->bts", q_image_patch * scale, k_mix * scale
        )  # More stable with f16 than dividing afterwards, (N x num_heads, L1, L1+L2)

        attn_output_weights = attn_output_weights.view(bs, self.num_heads, L1, L1 + L2)

        if self.use_key_padding_mask:
            attn_output_weights = attn_output_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),  # (N, 1, 1, L1+L2)
                float('-inf'),
            )
        attn_output_weights = attn_output_weights.view(bs * self.num_heads, L1, L1 + L2)

        attn_output_weights = th.softmax(attn_output_weights.float(), dim=-1).type(attn_output_weights.dtype)  # (N x num_heads, L1, L1+L2)

        attn_output = th.einsum("bts,bcs->bct", attn_output_weights, v_mix)  # (N x num_heads, C // num_heads, L1)
        attn_output = attn_output.reshape(bs, C, L1)  # (N, C, L1)

        # ----------------------------------------------- DSA -----------------------------------------------------------------------
        # 使用clip model + ip-adapter提取的圖像風格特徵 (key/value)
        if self.style_extractor is not None and self.image_feat is not None:
            style_extractor = self.style_extractor.to(k_layout.device)
            k_style, v_style = style_extractor(self.image_feat)
            k_style, v_style = k_style.to(k_layout.dtype), v_style.to(k_layout.dtype)
            if k_style.shape[0] != k_image_patch.shape[0]:
                repeat_factor = k_image_patch.shape[0] // k_style.shape[0]
                k_style = k_style.repeat(repeat_factor, 1, 1) # [B*H, 64, 4]
                v_style = v_style.repeat(repeat_factor, 1, 1) # [B*H, 64, 4]

            # 風格Cross Attention計算
            style_attn_dim = k_style.shape[1]
            style_scale = 1.0 / th.pow(th.tensor(style_attn_dim, device=x.device, dtype=x.dtype), 0.25)
            attn_output_weights_style = th.einsum(
                "bct,bcs->bts", q_image_patch_content_embedding * style_scale, k_style * style_scale
            )
            attn_output_weights_style = attn_output_weights_style.view(bs, self.num_heads, L1, -1)
            attn_output_weights_style = attn_output_weights_style.view(bs * self.num_heads, L1, -1)
            attn_output_weights_style = th.softmax(attn_output_weights_style.float(), dim=-1).type(attn_output_weights_style.dtype)
            attn_output_style = th.einsum("bts,bcs->bct", attn_output_weights_style, v_style)
            attn_output_style = attn_output_style.reshape(bs, C, L1)  # (N, C, L1)

            # 根據不同的block類型和解析度，調整風格影響力的trade off (output block後層)
            if self.type == 'output' and self.resolution == 32:
                cond_kwargs['DFCA_output_32_count'] = cond_kwargs.get('DFCA_output_32_count', 0) + 1
                if cond_kwargs['DFCA_output_32_count'] == 1:
                    beta = self.DSA_beta[0]
                    attn_output = (1 - beta) * attn_output + beta * attn_output_style
                elif cond_kwargs['DFCA_output_32_count'] == 2:
                    omega = self.DSA_beta[1]
                    attn_output = (1 - omega) * attn_output + omega * attn_output_style
                else:
                    theta = self.DSA_beta[2]
                    attn_output = (1 - theta) * attn_output + theta * attn_output_style
            else:
                attn_output = attn_output + 0.0 * attn_output_style

            # 每層block的OaCA都加入風格影響力-----------------------------------------------------
            # beta = 0.5
            # attn_output = (1 - beta) * attn_output + beta * attn_output_style
            # # ----------------------------------------------------------------------------------

            # 只有在input block的所有OaCA中加入風格影響力-----------------------------------------------------
            # beta = 0.5
            # if self.type == 'input':
            #     attn_output = (1 - beta) * attn_output + beta * attn_output_style
            # else:
            #     attn_output = attn_output + 0.0 * attn_output_style
            # # ----------------------------------------------------------------------------------

            # 只有在output block的所有OaCA中加入風格影響力------------------------------------------
            # beta = 0.5
            # if self.type == 'output':
            #     attn_output = (1 - beta) * attn_output + beta * attn_output_style
            # else:
            #     attn_output = attn_output + 0.0 * attn_output_style
            # # ------------------------------------------------------------------------------------

        else:
            attn_output_style = 0
        # --------------------------------------------------------------------------------------------------------------------------

        h = self.proj_out(attn_output) # OaCA計算的特徵

        output = (x + h).reshape(b, c, *spatial) # skip connection殘差連接，在原有的x上，加入OaCA調整

        if self.return_attention_embeddings:
            assert cond_kwargs is not None
            if extra_output is None:
                extra_output = {}
            extra_output.update({
                'type': self.type,
                'ds': self.ds,
                'resolution': self.resolution,
                'num_heads': self.num_heads,
                'num_channels': self.channels,
                'image_query_embeddings': image_patch_positional_embedding.detach().view(bs, -1, L1),  # N x C x L1
                # 'image_query_embeddings': qkv[:, :self.channels, :].detach(),  # N x C x L1
            })
            if cond_kwargs is not None:
                extra_output.update({
                    'layout_key_embeddings': layout_positional_embedding.detach().view(bs, -1, L2)  # N x C x L2

                    # 'layout_key_embeddings': kv_for_encoder_out[:, : self.channels, :].detach()  # N x C x L2
                })

        return output, extra_output # 在TimestepEmbedSequential計算，輸出的output就是TimestepEmbedSequential的return x


def count_flops_attn(model, _x, y):
    """
    A counter for the `thop` package to count the operations in an
    attention operation.
    Meant to be used like:
        macs, params = thop.profile(
            model,
            inputs=(inputs, timestamps),
            custom_ops={QKVAttention: QKVAttention.count_flops},
        )
    """
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    # We perform two matmuls with the same number of ops.
    # The first computes the weight matrix, the second computes
    # the combination of the value vectors.
    matmul_ops = 2 * b * (num_spatial ** 2) * c
    model.total_ops += th.DoubleTensor([matmul_ops])


class QKVAttentionLegacy(nn.Module):
    """
    A module which performs QKV attention. Matches legacy QKVAttention + input/ouput heads shaping
    """

    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv, encoder_kv=None, positional_embedding=None):
        """
        Apply QKV attention.

        :param qkv: an [N x (H * 3 * C) x T] tensor of Q_T, K_T, and V_T.
        :param encoder_kv: an [N x (H * 2 * C) x S] tensor of K_E, and V_E.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)

        if positional_embedding is not None:
            q = q + positional_embedding[None, :, :].to(q.dtype)  # [N, C, T]
            k = k + positional_embedding[None, :, :].to(q.dtype)  # [N, C, T]

        if encoder_kv is not None:
            assert encoder_kv.shape[1] == self.n_heads * ch * 2
            ek, ev = encoder_kv.reshape(bs * self.n_heads, ch * 2, -1).split(ch, dim=1)
            k = th.cat([ek, k], dim=-1)
            v = th.cat([ev, v], dim=-1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts", q * scale, k * scale
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class LayoutDiffusionUNetModel(nn.Module):
    """
    A UNetModel that conditions on layout with an encoding transformer.
    The full UNet model with attention and timestep embedding.

    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param num_res_blocks: number of residual blocks per downsample.
    :param attention_ds: a collection of downsample rates at which
        attention will take place. May be a set, list, or tuple.
        For example, if this contains 4, then at 4x downsampling, attention
        will be used.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param conv_resample: if True, use learned convolutions for upsampling and
        downsampling.
    :param dims: determines if the signal is 1D, 2D, or 3D.

    :param use_checkpoint: use gradient checkpointing to reduce memory usage.
    :param num_heads: the number of attention heads in each attention layer.
    :param num_heads_channels: if specified, ignore num_heads and instead use
                               a fixed channel width per attention head.
    :param num_heads_upsample: works with num_heads to set a different number
                               of heads for upsampling. Deprecated.
    :param use_scale_shift_norm: use a FiLM-like conditioning mechanism.
    :param resblock_updown: use residual blocks for up/downsampling.
    :param {
        layout_length: number of layout objects to expect.
        hidden_dim: width of the transformer.
        num_layers: depth of the transformer.
        num_heads: heads in the transformer.
        xf_final_ln: use a LayerNorm after the output layer.
        num_classes_for_layout_object: num of classes for layout object.
        mask_size_for_layout_object: mask size for layout object image.
    }

    """

    def __init__(
            self,
            layout_encoder,
            in_channels,
            model_channels,
            out_channels,
            num_res_blocks,
            attention_ds,
            encoder_channels=None,
            dropout=0,
            channel_mult=(1, 2, 4, 8),
            conv_resample=True,
            dims=2,
            use_checkpoint=False,
            use_fp16=False,
            num_heads=1,
            num_head_channels=-1,
            num_heads_upsample=-1,
            use_scale_shift_norm=False,
            resblock_updown=False,
            use_positional_embedding_for_attention=False,
            image_size=256,
            attention_block_type='GLIDE',
            num_attention_blocks=1,
            use_key_padding_mask=False,
            channels_scale_for_positional_embedding=1.0,
            norm_first=False,
            norm_for_obj_embedding=False,
            device=None,
            style_extractor_for_oaca=None,
            image_feat_for_oaca=None,
            ip_adapter_ckpt_path=None,
            is_training=False,
            use_LayDABridge=False,
            DSA_beta=[0.8, 0.2, 0.8]
    ):
        super().__init__()
        self.norm_for_obj_embedding = norm_for_obj_embedding
        self.channels_scale_for_positional_embedding = channels_scale_for_positional_embedding
        self.norm_first = norm_first
        self.use_key_padding_mask=use_key_padding_mask
        self.num_attention_blocks = num_attention_blocks
        self.attention_block_type = attention_block_type
        if self.attention_block_type == 'GLIDE':
            attention_block_fn = AttentionBlock
        elif self.attention_block_type == 'ObjectAwareCrossAttention':
            attention_block_fn = ObjectAwareCrossAttention

        self.image_size = image_size
        self.use_positional_embedding_for_attention = use_positional_embedding_for_attention

        self.layout_encoder = layout_encoder

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads
        self.in_channels = in_channels
        self.encoder_channels = encoder_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_ds = attention_ds
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.device=device
        self.style_extractor_for_oaca = style_extractor_for_oaca
        self.image_feat_for_oaca = image_feat_for_oaca
        self.ip_adapter_ckpt_path = ip_adapter_ckpt_path
        self.is_training = is_training
        self.use_LayDABridge = use_LayDABridge
        self.DSA_beta = DSA_beta

        # --- AdaIN Blocks ModuleList ------------------------------------
        self.adain_layers = nn.ModuleDict()
        self.alpha = nn.Parameter(torch.tensor(0.1))
        if not self.use_LayDABridge:
            self.alpha.requires_grad = False

        # 1024 通道：對應 Middle block輸出維度
        target_channels = int(model_channels * channel_mult[-1]) # 256 * 4 = 1024
        if target_channels == 1024:
            self.adain_layers['1024'] = AdaINBlock(1024) # concat
        # ----------------------------------------------------------------

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        ch = input_ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(conv_nd(dims, in_channels, ch, 3, padding=1))]
        )
        self._feature_size = ch
        input_block_chans = [ch]
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_ds:
                    print('encoder attention layer: ds = {}, resolution = {}'.format(ds, self.image_size // ds))
                    for _ in range(self.num_attention_blocks):
                        layers.append(
                            attention_block_fn(
                                ch,
                                use_checkpoint=use_checkpoint,
                                num_heads=num_heads,
                                num_head_channels=num_head_channels,
                                encoder_channels=encoder_channels,
                                ds=ds,
                                resolution=int(self.image_size // ds),
                                type='input',
                                use_positional_embedding=self.use_positional_embedding_for_attention,
                                use_key_padding_mask=self.use_key_padding_mask,
                                channels_scale_for_positional_embedding=self.channels_scale_for_positional_embedding,
                                norm_first=self.norm_first,
                                norm_for_obj_embedding=self.norm_for_obj_embedding,
                                device=self.device,
                                style_extractor_for_oaca=self.style_extractor_for_oaca,
                                image_feat_for_oaca=self.image_feat_for_oaca,
                                ip_adapter_ckpt_path=self.ip_adapter_ckpt_path,
                                is_training=self.is_training,
                                use_LayDABridge=self.use_LayDABridge,
                                DSA_beta=self.DSA_beta
                            )
                        )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        print('middle attention layer: ds = {}, resolution = {}'.format(ds, self.image_size // ds))
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            attention_block_fn(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                encoder_channels=encoder_channels,
                ds=ds,
                resolution=int(self.image_size // ds),
                type='middle',
                use_positional_embedding=self.use_positional_embedding_for_attention,
                use_key_padding_mask=self.use_key_padding_mask,
                channels_scale_for_positional_embedding=self.channels_scale_for_positional_embedding,
                norm_first=self.norm_first,
                norm_for_obj_embedding=self.norm_for_obj_embedding,
                device=self.device,
                style_extractor_for_oaca=self.style_extractor_for_oaca,
                image_feat_for_oaca=self.image_feat_for_oaca,
                ip_adapter_ckpt_path=self.ip_adapter_ckpt_path,
                is_training=self.is_training,
                use_LayDABridge=self.use_LayDABridge,
                DSA_beta=self.DSA_beta
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=int(model_channels * mult),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(model_channels * mult)
                if ds in attention_ds:
                    print('decoder attention layer: ds = {}, resolution = {}'.format(ds, self.image_size // ds))
                    for _ in range(self.num_attention_blocks):
                        layers.append(
                            attention_block_fn(
                                ch,
                                use_checkpoint=use_checkpoint,
                                num_heads=num_heads_upsample,
                                num_head_channels=num_head_channels,
                                encoder_channels=encoder_channels,
                                ds=ds,
                                resolution=int(self.image_size // ds),
                                type='output',
                                use_positional_embedding=self.use_positional_embedding_for_attention,
                                use_key_padding_mask=self.use_key_padding_mask,
                                channels_scale_for_positional_embedding=self.channels_scale_for_positional_embedding,
                                norm_first=self.norm_first,
                                norm_for_obj_embedding=self.norm_for_obj_embedding,
                                device=self.device,
                                style_extractor_for_oaca=self.style_extractor_for_oaca,
                                image_feat_for_oaca=self.image_feat_for_oaca,
                                ip_adapter_ckpt_path=self.ip_adapter_ckpt_path,
                                is_training=self.is_training,
                                use_LayDABridge=self.use_LayDABridge,
                                DSA_beta=self.DSA_beta
                            )
                        )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            SiLU(),
            zero_module(conv_nd(dims, input_ch, out_channels, 3, padding=1)),
        )
        self.use_fp16 = use_fp16

    def convert_to_fp16(self):
        """
        Convert the torso of the model to float16.
        """
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)
        self.layout_encoder.convert_to_fp16()

    def forward(self, x, timesteps, obj_class=None, obj_bbox=None, obj_mask=None, is_valid_obj=None, style_stats=None, **kwargs):
        hs, extra_outputs = [], []

        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        layout_outputs = self.layout_encoder(   # 來自layout_encoder.LayoutTransformerEncoder
            obj_class=obj_class,
            obj_bbox=obj_bbox,
            obj_mask=obj_mask,
            is_valid_obj=is_valid_obj
        )

        layout_outputs["DFCA_output_32_count"] = 0

        xf_proj, xf_out = layout_outputs["xf_proj"], layout_outputs["xf_out"] # xf_proj: [1, 1024], xf_out: [1, 256, 10]
        emb = emb + xf_proj.to(emb) # xf_proj只是轉換與timestep_embedding一樣的數據型態，xf_proj: [1, 1024]

        h = x.type(self.dtype) # [1, 3, 256, 256]

        if style_stats is None and hasattr(self, 'target_style_stats'):
            style_stats = self.target_style_stats
        
        for module in self.input_blocks:
            h, extra_output = module(h, emb, layout_outputs) # 傳至TimestepEmbedSequential計算，TimestepEmbedSequential forward return x等於輸出h
            if extra_output is not None:
                extra_outputs.append(extra_output)
            hs.append(h)
        h, extra_output = self.middle_block(h, emb, layout_outputs) # h shape: [1, 1024, 8, 8]

        # ------------------ AdaSG ----------------------------------
        if self.use_LayDABridge:
            current_channels = h.shape[1]
            channels_key = str(current_channels) # '1024'

            if style_stats is not None and channels_key in style_stats and channels_key in self.adain_layers: 
                mean, std = style_stats[channels_key] 
                adain_block = self.adain_layers[channels_key] 

                h_adain = adain_block(h, mean, std)

                h = (1 - self.alpha) * h + self.alpha * h_adain
        # ----------------------------------------------------------

        if extra_output is not None:
            extra_outputs.append(extra_output)
        for module in self.output_blocks:
            h = th.cat([h, hs.pop()], dim=1)
            h, extra_output = module(h, emb, layout_outputs)
            if extra_output is not None:
                extra_outputs.append(extra_output)
        h = h.type(x.dtype)
        h = self.out(h)

        return [h, extra_outputs]

class TransformNetwork(nn.Module):    
    def __init__(self):        
        super(TransformNetwork, self).__init__()        
        
        self.layers = nn.Sequential(            
            ConvLayer(3, 32, 9, 1),
            ConvLayer(32, 64, 3, 2),
            ConvLayer(64, 128, 3, 2),
            
            ResidualLayer(128, 128, 3, 1),
            ResidualLayer(128, 128, 3, 1),
            ResidualLayer(128, 128, 3, 1),
            ResidualLayer(128, 128, 3, 1),
            ResidualLayer(128, 128, 3, 1),
            
            DeconvLayer(128, 64, 3, 1),
            DeconvLayer(64, 32, 3, 1),
            ConvLayer(32, 3, 9, 1, activation='linear'))
        
    def forward(self, x):
        return self.layers(x)

class ConvLayer(nn.Module):    
    def __init__(self, in_ch, out_ch, kernel_size, stride, pad='reflect', activation='relu', normalization='instance'):        
        super(ConvLayer, self).__init__()
        
        # padding
        if pad == 'reflect':            
            self.pad = nn.ReflectionPad2d(kernel_size//2)
        elif pad == 'zero':
            self.pad = nn.ZeroPad2d(kernel_size//2)
        else:
            raise NotImplementedError("Not expected pad flag !!!")
    
            
        # convolution
        self.conv_layer = nn.Conv2d(in_ch, out_ch, 
                                    kernel_size=kernel_size,
                                    stride=stride)
        
        # activation
        if activation == 'relu':
            self.activation = nn.ReLU()        
        elif activation == 'linear':
            self.activation = lambda x : x
        else:
            raise NotImplementedError("Not expected activation flag !!!")

        # normalization 
        if normalization == 'instance':            
            self.normalization = nn.InstanceNorm2d(out_ch, affine=True)
        else:
            raise NotImplementedError("Not expected normalization flag !!!")

    def forward(self, x):
        x = self.pad(x)
        x = self.conv_layer(x)
        x = self.normalization(x)
        x = self.activation(x)        
        return x
    
class ResidualLayer(nn.Module):    
    def __init__(self, in_ch, out_ch, kernel_size, stride, pad='reflect', normalization='instance'):        
        super(ResidualLayer, self).__init__()
        
        self.conv1 = ConvLayer(in_ch, out_ch, kernel_size, stride, pad, 
                               activation='relu', 
                               normalization=normalization)
        
        self.conv2 = ConvLayer(out_ch, out_ch, kernel_size, stride, pad, 
                               activation='linear', 
                               normalization=normalization)
        
    def forward(self, x):
        y = self.conv1(x)
        return self.conv2(y) + x
        
class DeconvLayer(nn.Module):    
    def __init__(self, in_ch, out_ch, kernel_size, stride, pad='reflect', activation='relu', normalization='instance', upsample='nearest'):        
        super(DeconvLayer, self).__init__()
        
        # upsample
        self.upsample = upsample
        
        # pad
        if pad == 'reflect':            
            self.pad = nn.ReflectionPad2d(kernel_size//2)
        elif pad == 'zero':
            self.pad = nn.ZeroPad2d(kernel_size//2)
        else:
            raise NotImplementedError("Not expected pad flag !!!")        
        
        # conv
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride)
        
        # activation
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'linear':
            self.activation = lambda x : x
        else:
            raise NotImplementedError("Not expected activation flag !!!")
        
        # normalization
        if normalization == 'instance':
            self.normalization = nn.InstanceNorm2d(out_ch, affine=True)
        else:
            raise NotImplementedError("Not expected normalization flag !!!")
        
    def forward(self, x):
        x = nn.functional.interpolate(x, scale_factor=2, mode=self.upsample)        
        x = self.pad(x)
        x = self.conv(x)
        x = self.normalization(x)        
        x = self.activation(x)        
        return x
