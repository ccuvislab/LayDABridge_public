import os
import glob

def generate_txt_list(image_dir, output_file):
    """
    讀取資料夾內的所有影像檔名，並生成不含副檔名的 txt 清單
    """
    # 1. 設定支援的影像格式
    valid_extensions = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
    
    # 2. 獲取資料夾內所有檔案路徑 (包含子資料夾)
    all_files = []
    for ext in valid_extensions:
        # recursive=True 會連同子資料夾裡的圖片一起抓
        all_files.extend(glob.glob(os.path.join(image_dir, "**", f"*{ext}"), recursive=True))
    
    if not all_files:
        print(f"❌ 在 {image_dir} 找不到任何影像檔案！")
        return

    # 3. 提取檔名 (不含副檔名) 並排序
    # os.path.splitext(os.path.basename(f))[0] 會把 /path/to/train1.png 變成 train1
    file_names = sorted([os.path.splitext(os.path.basename(f))[0] for f in all_files])

    # 4. 寫入 txt 檔案
    try:
        # 確保輸出的資料夾存在
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for name in file_names:
                f.write(f"{name}\n")
        
        print(f"✅ 成功生成清單！")
        print(f"📍 輸出路徑: {output_file}")
        print(f"📊 總計檔名數量: {len(file_names)}")
        
    except Exception as e:
        print(f"❌ 寫入檔案時發生錯誤: {e}")

if __name__ == "__main__":
    # =====================================================================
    # ⚠️ 使用者設定區
    # =====================================================================
    # 圖片存放的根目錄
    IMG_DIR = "/path/to/LayDABridge/DA_generation_datasets/Layout_foggy/LayoutDiffusion_generated/Method_3/Images"
    
    # 輸出的 txt 檔案路徑 (通常放在 ImageSets/Main/ 下)
    # 如果您正在準備訓練集，請命名為 train.txt
    SAVE_PATH = "/path/to/ProbabilisticTeacher/training_txt/Method3_Foggy_train.txt"
    # =====================================================================

    generate_txt_list(IMG_DIR, SAVE_PATH)