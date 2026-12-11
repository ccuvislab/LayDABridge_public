import torch
import torch.nn as nn
from PIL import Image
import os
import glob
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
import argparse 

class CLIPScoreEvaluator:
    def __init__(self, device='cuda', model_name="openai/clip-vit-base-patch32"):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Loading CLIP model: {model_name}...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

    def get_image_features(self, image_path):
        try:
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                features = self.model.get_image_features(**inputs)
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            return features
        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            return None

    def evaluate(self, gen_folder, ref_path, mode='ld'):
        # 加入 recursive=True 支援子資料夾搜尋
        gen_files = sorted(glob.glob(os.path.join(gen_folder, "**", "*.*"), recursive=True))
        
        if os.path.isfile(ref_path):
            ref_files = [ref_path]
        else:
            ref_files = sorted(glob.glob(os.path.join(ref_path, "**", "*.*"), recursive=True))
        
        valid_ext = ('.jpg', '.jpeg', '.png')
        gen_files = [f for f in gen_files if f.lower().endswith(valid_ext)]
        ref_files = [f for f in ref_files if f.lower().endswith(valid_ext)]

        if not gen_files or not ref_files:
            print("Error: No images found.")
            return

        print(f"[{mode.upper()}] Start CLIP Score Evaluation...")
        print(f"Generated: {len(gen_files)}, Reference: {len(ref_files)}")

        ref_feats_list = []
        for f in ref_files:
            feat = self.get_image_features(f)
            if feat is not None:
                ref_feats_list.append(feat)
        
        if not ref_feats_list:
            print("Error: Could not extract reference features.")
            return

        ref_feats_stack = torch.cat(ref_feats_list, dim=0) 

        total_score = 0.0
        count = 0

        for gen_f in tqdm(gen_files):
            gen_feat = self.get_image_features(gen_f) 
            if gen_feat is None: continue

            sims = torch.matmul(gen_feat, ref_feats_stack.T)
            
            if mode == 'db':
                score = sims.mean().item()
            else:
                score = sims.mean().item()

            total_score += score
            count += 1

        avg_clip_score = total_score / count
        print(f"\n✅ [{mode.upper()}] Average CLIP Score: {avg_clip_score:.4f} (Max 1.0)")
        return avg_clip_score

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate CLIP Score")
    parser.add_argument("--gen_folder", type=str, required=True, help="生成圖片的資料夾路徑")
    parser.add_argument("--ref_img_path", type=str, required=True, help="參考圖片(或資料夾)的路徑")
    parser.add_argument("--mode", type=str, default="ld", choices=["ld", "db"], help="評估模式")
    
    args = parser.parse_args()

    evaluator = CLIPScoreEvaluator()
    evaluator.evaluate(
        gen_folder=args.gen_folder, 
        ref_path=args.ref_img_path, 
        mode=args.mode
    )