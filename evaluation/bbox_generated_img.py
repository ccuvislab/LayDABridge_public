import cv2
import os
from ultralytics import YOLO
import argparse

def detect_cityscapes_names_only(image_path, output_path=None):
    # 1. 載入模型
    model = YOLO('./evaluation/YOLO/yolov8n.pt')

    # 2. 定義 Cityscapes 相關類別 (COCO ID)
    # 包含: 人, 腳踏車, 車, 機車, 巴士, 火車, 卡車, 紅綠燈, 停車標誌
    cityscapes_classes = [0, 1, 2, 3, 5, 6, 7, 9, 11]

    # 3. 讀取影像
    img = cv2.imread(image_path)
    if img is None:
        print(f"錯誤: 無法讀取影像 {image_path}")
        return

    # 4. 進行偵測
    results = model(img, conf=0.5)
    result = results[0]
    
    # 設定顏色 (綠色 BGR)
    color = (0, 255, 0)
    thickness = 2

    # 5. 遍歷偵測結果
    for box in result.boxes:
        cls_id = int(box.cls[0])
        
        # 篩選類別
        if cls_id in cityscapes_classes:
            # 取得座標
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # --- 只取得名稱，不加信心度 ---
            label_text = model.names[cls_id]

            # 畫綠框
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            
            # 寫上純文字名稱
            text_y = y1 - 5 if y1 - 5 > 10 else y1 + 15
            cv2.putText(img, label_text, (x1, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 6. 儲存結果 (若未指定 output_path 則預設存在同目錄下的 bbox_result.jpg)
    if not output_path:
        base, ext = os.path.splitext(image_path)
        output_path = f"{base}_boxed{ext}"

    # 自動檢查並建立輸出的父資料夾
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"自動建立資料夾: {output_dir}")

    cv2.imwrite(output_path, img)
    print(f"已成功儲存畫框影像至: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Cityscapes Object Detection (Save Only)")
    parser.add_argument("--image_path", type=str, required=True, help="要偵測的輸入影像路徑")
    parser.add_argument("--output_path", type=str, default=None, help="儲存結果的影像路徑 (選填)")
    
    args = parser.parse_args()

    detect_cityscapes_names_only(
        image_path=args.image_path, 
        output_path=args.output_path
    )