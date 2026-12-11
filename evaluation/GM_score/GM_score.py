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
import argparse 

class GMScoreEvaluator:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.vgg = vgg.to(self.device).eval()
        
        self.style_layers = {
            '1': 'relu1_1',
            '6': 'relu2_1',
            '11': 'relu3_1',
            '20': 'relu4_1'
        }

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])

    def get_gram_matrix(self, input_tensor):
        b, c, h, w = input_tensor.size()
        features = input_tensor.view(b * c, h * w)
        G = torch.mm(features, features.t())
        return G.div(b * c * h * w)

    def extract_gram_matrices(self, image_tensor):
        grams = {}
        x = image_tensor
        for name, layer in self.vgg._modules.items():
            x = layer(x)
            if name in self.style_layers:
                grams[name] = self.get_gram_matrix(x)
        return grams

    def calculate_pair_metric(self, img_gen, img_ref):
        grams_gen = self.extract_gram_matrices(img_gen)
        grams_ref = self.extract_gram_matrices(img_ref)
        
        total_mse = 0.0
        layer_count = 0
        
        for name in self.style_layers:
            g_gen = grams_gen[name]
            g_ref = grams_ref[name]
            
            mse = torch.mean((g_gen - g_ref) ** 2)
            total_mse += mse.item()
            layer_count += 1
            
        avg_mse = total_mse / layer_count
        
        if avg_mse == 0:
            return 100.0
            
        gm_score = -10 * np.log10(avg_mse + 1e-10)
        return gm_score

    def load_image(self, path):
        try:
            img = Image.open(path).convert('RGB')
            return self.transform(img).unsqueeze(0).to(self.device)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None

    def evaluate(self, gen_folder, ref_path, mode='layout'):
        # 加入 recursive=True 支援子資料夾搜尋
        gen_files = sorted(glob.glob(os.path.join(gen_folder, "**", "*.*"), recursive=True))
        
        if os.path.isfile(ref_path):
            ref_files = [ref_path]
        else:
            ref_files = sorted(glob.glob(os.path.join(ref_path, "**", "*.*"), recursive=True))
        
        gen_files = [f for f in gen_files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        ref_files = [f for f in ref_files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        if not gen_files or not ref_files:
            print("Error: No images found.")
            return

        print(f"Start Evaluation... Mode: {mode}")
        print(f"Generated Images: {len(gen_files)}")
        print(f"Reference Images: {len(ref_files)}")

        scores = []
        
        refs_loaded = [self.load_image(p) for p in ref_files]
        refs_loaded = [img for img in refs_loaded if img is not None]

        for idx, gen_path in enumerate(gen_files):
            gen_img = self.load_image(gen_path)
            if gen_img is None: continue
            
            if mode == 'layout':
                score = self.calculate_pair_metric(gen_img, refs_loaded[0])
                scores.append(score)
                
            elif mode == 'dreambooth':
                img_scores = []
                for ref_img in refs_loaded:
                    s = self.calculate_pair_metric(gen_img, ref_img)
                    img_scores.append(s)
                scores.append(np.mean(img_scores))

            if (idx + 1) % 50 == 0:
                print(f"Processed {idx + 1}/{len(gen_files)}...")

        final_avg_gm = np.mean(scores)
        print(f"\n====== Final Results ({mode}) ======")
        print(f"GM Score (Mean): {final_avg_gm:.4f} (Higher is Better)")
        return final_avg_gm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate GM Score")
    parser.add_argument("--gen_folder", type=str, required=True, help="生成圖片的資料夾路徑")
    parser.add_argument("--ref_img_path", type=str, required=True, help="參考圖片(或資料夾)的路徑")
    parser.add_argument("--mode", type=str, default="layout", choices=["layout", "dreambooth"], help="評估模式")
    
    args = parser.parse_args()

    evaluator = GMScoreEvaluator()
    evaluator.evaluate(
        gen_folder=args.gen_folder,
        ref_path=args.ref_img_path,
        mode=args.mode
    )