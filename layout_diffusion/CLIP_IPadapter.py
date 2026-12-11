import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from safetensors.torch import load_file

class ImageProjModel(nn.Module):
    def __init__(self, input_dim=1024, output_dim=768, num_tokens=4):
        super().__init__()
        self.proj = nn.Linear(input_dim, num_tokens * output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.out_dim = output_dim
        self.num_tokens = num_tokens

    def forward(self, x):
        x = self.proj(x)
        x = x.view(x.shape[0], self.num_tokens, self.out_dim)
        x = self.norm(x)
        return x


class StyleFeatureExtractorWithIPAdapterProj(nn.Module):
    def __init__(self,
                 ip_adapter_ckpt_path,
                 key_dim=64, # 128 -> 64 for using q_image_patch_content_embedding
                 value_dim=64,
                 device=None):
        super().__init__()
        self.device = device

        full_state = load_file(ip_adapter_ckpt_path)
        image_proj_state_dict = {
            k.replace("image_proj.", ""): v
            for k, v in full_state.items()
            if k.startswith("image_proj.")
        }
        
        self.image_proj = ImageProjModel().to(device)
        self.image_proj.load_state_dict(image_proj_state_dict)

        for name, param in self.image_proj.named_parameters():
            if "proj" in name or "norm" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.key_proj = nn.Linear(768, key_dim)
        self.key_proj = self.key_proj.to(self.device)

        self.value_proj = nn.Linear(768, value_dim)
        self.value_proj = self.value_proj.to(self.device)


    def forward(self, image_feat):  # [B, 3, H, W]
        token_feat = self.image_proj(image_feat)  # [B, 4, 768]

        k = self.key_proj(token_feat).transpose(1, 2)  # [B, 64, 4]
        v = self.value_proj(token_feat).transpose(1, 2)  # [B, 64, 4]
        
        # k = F.adaptive_avg_pool1d(token_feat, 64) # [B, 4, 768] -> [B, 4, 64]
        # v = F.adaptive_avg_pool1d(token_feat, 64) # [B, 4, 768] -> [B, 4, 64]
        # k = k.transpose(1, 2) # [B, 4, 64] -> [B, 64, 4]
        # v = v.transpose(1, 2) # [B, 4, 768] -> [B, 64, 4]

        return k, v
