import os
import json
import xml.etree.ElementTree as ET

# =====================================================================
# ⚙️ 設定區：每次轉換前，請確認這裡的路徑
# =====================================================================

# 1. 您的 Annotations 資料夾路徑 (所有 XML 存放的地方)
xml_dir = "/path/to/LayDABridge/DA_generation_datasets/Layout_foggy/LayoutDiffusion_generated/Method_3/Annotations" 

# 2. 您的 txt 清單路徑 (包含那 300 張生成的影像檔名，不要副檔名)
txt_file = "/path/to/MRT/training_txt/Foggy_Method3.txt" 

# 3. 輸出的 JSON 檔名與路徑
out_json = "/path/to/MRT/Method3_json/Foggy_Method3.json"               

# 4. 定義您的 8 個類別 (已幫您修正為 MRT 官方 JSON 的順序！)
classes = ["person", "car", "train", "rider", "truck", "motorcycle", "bicycle", "bus"]

# =====================================================================

def get_category_id(name):
    """將文字類別轉換為 COCO 格式的數字 ID (從 1 開始)"""
    if name in classes:
        return classes.index(name) + 1 
    return None

def convert():
    # 初始化 COCO 標準格式的字典
    coco_format = {
        "images": [],
        "annotations": [],
        "categories": []
    }
    
    # 寫入類別資訊到 categories
    for i, cls in enumerate(classes):
        coco_format["categories"].append({"id": i + 1, "name": cls})

    image_id = 1
    annotation_id = 1
    
    # 讀取 txt 檔案，取得要轉換的檔名清單
    if not os.path.exists(txt_file):
        print(f"❌ 找不到 txt 檔案：{txt_file}")
        return
        
    with open(txt_file, 'r') as f:
        # os.path.splitext 用來防呆：即使 txt 裡不小心寫成了 .jpg 或 .xml，這裡也會強制只抓主檔名
        # file_list = [os.path.splitext(line.strip())[0] for line in f.readlines() if line.strip()]
        file_list = []
        for line in f.readlines():
            line = line.strip()
            if line:
                # 1. 用空格切開，只取第一個元素 (防止後面有帶標籤數字)
                clean_name = line.split()[0]
                # 2. 去掉可能的路徑，只留最後的檔名 (防止帶有資料夾路徑)
                clean_name = clean_name.split('/')[-1]
                # 3. 直接存入清單，不使用 splitext 切割
                file_list.append(clean_name)
    
    print(f"📄 根據 {txt_file}，清單共有 {len(file_list)} 筆資料準備轉換...")
    
    success_count = 0
    missing_count = 0

    # 針對清單上的每一個檔名去抓 XML
    for filename_no_ext in file_list:
        xml_file = filename_no_ext + ".xml"
        xml_path = os.path.join(xml_dir, xml_file)
        
        # 檢查該 XML 存不存在
        if not os.path.exists(xml_path):
            print(f"⚠️ 找不到對應的 XML 檔案: {xml_file}，已自動略過。")
            missing_count += 1
            continue

        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # --- 1. 處理 Image 資訊 (已依照需求修改) ---
            # 強制加上 LayDABridge/ 前綴，並統一使用 .jpg 副檔名
            image_filename = f"{filename_no_ext}.png"
            
            size = root.find('size')
            width = int(size.find('width').text)
            height = int(size.find('height').text)
            
            image_info = {
                "id": image_id,
                "width": width,
                "height": height,
                "file_name": image_filename,
                "seg_file_name": ""  # 預留空字串，對齊官方欄位格式
            }
            coco_format["images"].append(image_info)
            
            # --- 2. 處理 Annotations (標註) 資訊 ---
            for obj in root.findall('object'):
                name = obj.find('name').text
                cat_id = get_category_id(name)
                
                # 如果遇到不在 8 類裡面的物件，就略過不轉
                if cat_id is None:
                    continue 
                    
                bndbox = obj.find('bndbox')
                xmin = float(bndbox.find('xmin').text)
                ymin = float(bndbox.find('ymin').text)
                xmax = float(bndbox.find('xmax').text)
                ymax = float(bndbox.find('ymax').text)
                
                # VOC 轉 COCO 格式: [x_左上, y_左上, 寬度, 高度]
                bw = xmax - xmin
                bh = ymax - ymin
                
                ann_info = {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": cat_id,
                    "iscrowd": 0,
                    "area": bw * bh,
                    "bbox": [xmin, ymin, bw, bh],
                    "segmentation": [] 
                }
                coco_format["annotations"].append(ann_info)
                annotation_id += 1
                
            image_id += 1
            success_count += 1
            
        except Exception as e:
            print(f"❌ 處理 {xml_file} 時發生錯誤: {e}")

    # --- 3. 儲存為 JSON 檔案 (已依照需求加入 indent 排版) ---
    print(f"\n⏳ 正在將資料寫入 JSON 檔，這可能需要幾秒鐘...")
    with open(out_json, 'w') as f:
        # indent=4 會讓輸出的 JSON 自動縮排分層，不再擠成一團
        json.dump(coco_format, f, indent=4) 
    
    print("=========================================================")
    print(f"✅ 轉換大功告成！")
    print(f"📊 總結：成功轉換 {success_count} 個檔案，略過 {missing_count} 個找不到的檔案。")
    print(f"📁 產出檔案位址：{out_json}")
    print("=========================================================")

if __name__ == "__main__":
    convert()