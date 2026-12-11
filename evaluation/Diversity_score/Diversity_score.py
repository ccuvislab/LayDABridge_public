import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import lpips
import glob
import os
import random
import numpy as np
import itertools
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import argparse

class DiversityEvaluator:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.loss_fn = lpips.LPIPS(net='alex').to(self.device)
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def load_image(self, path):
        try:
            img = Image.open(path).convert('RGB')
            return self.transform(img).unsqueeze(0).to(self.device)
        except:
            return None

    def evaluate(self, image_folder, num_pairs=1000, seed=42, use_all_pairs=False):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # 加入 recursive=True 支援子資料夾搜尋
        files = sorted(glob.glob(os.path.join(image_folder, "**", "*.*"), recursive=True))
        files = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        n_imgs = len(files)
        if n_imgs < 2:
            print("Error: Need at least 2 images.")
            return 0.0

        if use_all_pairs:
            pairs = list(itertools.combinations(files, 2))
            print(f"Mode: All Pairs Calculation (Total {len(pairs)} pairs)")
        else:
            pairs = []
            for _ in range(num_pairs):
                pairs.append(random.sample(files, 2))
            print(f"Mode: Random Sampling (Fixed Seed={seed}, Sample {num_pairs} pairs)")

        print(f"Calculating Diversity for {n_imgs} images...")
        
        scores = []
        for path1, path2 in tqdm(pairs):
            img1 = self.load_image(path1)
            img2 = self.load_image(path2)
            
            if img1 is None or img2 is None: continue
            
            with torch.no_grad():
                dist = self.loss_fn(img1, img2)
                scores.append(dist.item())
        
        if len(scores) == 0: return 0.0

        avg_dist = np.mean(scores)
        std_dist = np.std(scores)
        
        print(f"\n====== Diversity Results ======")
        print(f"✅ Diversity Score (Mean LPIPS): {avg_dist:.4f}")
        print(f"ℹ️  Standard Deviation: {std_dist:.4f}")
        
        return avg_dist

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate Diversity Score (LPIPS)")
    parser.add_argument("--gen_folder", type=str, required=True, help="要計算多樣性的生成圖資料夾路徑")
    
    args = parser.parse_args()

    d_eval = DiversityEvaluator()
    d_eval.evaluate(
        image_folder=args.gen_folder,
        use_all_pairs=True 
    )