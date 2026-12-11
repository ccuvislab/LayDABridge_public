import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import glob
import numpy as np
from tqdm import tqdm
import argparse

class KIDEvaluator:
    def __init__(self, device='cuda', batch_size=32):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        
        self.inception = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
        self.inception.fc = nn.Identity() 
        self.inception.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def get_features(self, image_folder):
        # 加入 recursive=True 支援子資料夾搜尋
        files = sorted(glob.glob(os.path.join(image_folder, "**", "*.*"), recursive=True))
        files = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        if len(files) == 0:
            print(f"Warning: No images in {image_folder}")
            return None

        features = []
        for i in tqdm(range(0, len(files), self.batch_size), desc=f"Extracting features from {os.path.basename(image_folder)}"):
            batch_files = files[i : i + self.batch_size]
            batch_imgs = []
            
            for f in batch_files:
                try:
                    img = Image.open(f).convert("RGB")
                    img = self.transform(img)
                    batch_imgs.append(img)
                except:
                    continue
            
            if not batch_imgs: continue
            
            batch_tensor = torch.stack(batch_imgs).to(self.device)
            
            with torch.no_grad():
                feat = self.inception(batch_tensor)
            
            features.append(feat.cpu().numpy())
            
        if len(features) > 0:
            return np.concatenate(features, axis=0) 
        return None

    def polynomial_kernel(self, X, Y):
        m, d = X.shape
        n, _ = Y.shape
        
        gamma = 1.0 / d
        dot = X @ Y.T 
        return (gamma * dot + 1.0) ** 3

    def compute_kid(self, X, Y):
        m = X.shape[0]
        n = Y.shape[0]

        K_XX = self.polynomial_kernel(X, X)
        K_YY = self.polynomial_kernel(Y, Y)
        K_XY = self.polynomial_kernel(X, Y)

        sum_XX = (K_XX.sum() - np.trace(K_XX)) / (m * (m - 1))
        sum_YY = (K_YY.sum() - np.trace(K_YY)) / (n * (n - 1))
        sum_XY = K_XY.mean()

        kid = sum_XX + sum_YY - 2 * sum_XY
        return kid

    def evaluate(self, gen_folder, real_folder):
        print(f"Start KID Evaluation...")
        print(f"Generated: {gen_folder}")
        print(f"Real (Ref): {real_folder}")

        feats_gen = self.get_features(gen_folder)
        feats_real = self.get_features(real_folder)

        if feats_gen is None or feats_real is None:
            print("Error: Feature extraction failed.")
            return

        print(f"Features extracted. Gen: {feats_gen.shape}, Real: {feats_real.shape}")
        
        score = self.compute_kid(feats_gen, feats_real)
        
        print(f"\n✅ KID Score: {score:.6f} (越小越好, 越接近0代表分佈越像)")
        return score

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate KID Score")
    parser.add_argument("--gen_folder", type=str, required=True, help="生成圖片的資料夾路徑")
    parser.add_argument("--real_folder", type=str, required=True, help="真實圖片(Ref)的大資料夾路徑")
    
    args = parser.parse_args()

    kid_eval = KIDEvaluator()
    kid_eval.evaluate(
        gen_folder=args.gen_folder, 
        real_folder=args.real_folder
    )