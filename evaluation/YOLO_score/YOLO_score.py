import os
import glob
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from tqdm import tqdm
from collections import Counter
import argparse

class YOLOv4_mAP_Evaluator:
    def __init__(self, cfg_path='./evaluation/YOLO/yolov4.cfg', weights_path='./evaluation/YOLO/yolov4.weights', conf_thres=0.001, nms_thres=0.5):
        self.conf_thres = conf_thres
        self.nms_thres = nms_thres
        self.iou_thres = 0.5 

        print(f"Loading YOLOv4 from {weights_path} ...")
        self.net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)
        
        print("Switching to CPU mode (Standard OpenCV does not support CUDA)...")
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]

        self.coco_classes = [
            "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light",
            "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
            "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
            "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard",
            "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
            "teddy bear", "hair drier", "toothbrush"
        ]
        
        self.class_to_id = {name: i for i, name in enumerate(self.coco_classes)}

        self.xml_mapping = {
            'person': 'person', 'pedestrian': 'person', 'rider': 'person',
            'car': 'car', 'truck': 'truck', 'bus': 'bus', 'train': 'train',
            'motorcycle': 'motorbike', 'motorbike': 'motorbike',
            'bicycle': 'bicycle', 'bike': 'bicycle',
            'traffic light': 'traffic light', 'traffic_light': 'traffic light',
            'stop sign': 'stop sign',
        }

    def detect_image(self, img_path):
        img = cv2.imread(img_path)
        if img is None: return []
        height, width, _ = img.shape
        
        blob = cv2.dnn.blobFromImage(img, 1/255.0, (416, 416), (0, 0, 0), swapRB=True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_layers)
        
        boxes, confidences, class_ids = [], [], []
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > self.conf_thres:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_thres, self.nms_thres)
        
        results = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                results.append([class_ids[i], confidences[i], x, y, x+w, y+h])
        
        return results

    def parse_xml_gt(self, xml_path):
        if not os.path.exists(xml_path): return []
        tree = ET.parse(xml_path)
        root = tree.getroot()
        gt_boxes = []
        
        for obj in root.findall('object'):
            raw_name = obj.find('name').text.lower().strip()
            
            if raw_name in self.xml_mapping:
                coco_name = self.xml_mapping[raw_name]
            elif raw_name in self.class_to_id:
                coco_name = raw_name
            else:
                continue 
            
            class_id = self.class_to_id[coco_name]
            
            bndbox = obj.find('bndbox')
            x1 = float(bndbox.find('xmin').text)
            y1 = float(bndbox.find('ymin').text)
            x2 = float(bndbox.find('xmax').text)
            y2 = float(bndbox.find('ymax').text)
            
            gt_boxes.append([class_id, x1, y1, x2, y2])
            
        return gt_boxes

    def calculate_iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (area1 + area2 - inter + 1e-6)

    def compute_map(self, pred_boxes, true_boxes):
        import torch
        average_precisions = []
        
        for c in range(len(self.coco_classes)):
            detections = [box for box in pred_boxes if box[1] == c]
            ground_truths = [box for box in true_boxes if box[1] == c]
            
            amount_bboxes = Counter([gt[0] for gt in ground_truths])
            
            for key, val in amount_bboxes.items():
                amount_bboxes[key] = torch.zeros(val) 
            
            detections.sort(key=lambda x: x[2], reverse=True)
            
            TP = torch.zeros((len(detections)))
            FP = torch.zeros((len(detections)))
            total_true_bboxes = len(ground_truths)
            
            if total_true_bboxes == 0:
                continue
            
            for detection_idx, detection in enumerate(detections):
                ground_truth_img = [bbox for bbox in ground_truths if bbox[0] == detection[0]]
                
                num_gts = len(ground_truth_img)
                best_iou = 0
                best_gt_idx = -1
                
                for idx, gt in enumerate(ground_truth_img):
                    iou = self.calculate_iou(detection[3:], gt[2:])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = idx
                
                if best_iou > self.iou_thres:
                    if amount_bboxes[detection[0]][best_gt_idx] == 0:
                        TP[detection_idx] = 1
                        amount_bboxes[detection[0]][best_gt_idx] = 1
                    else:
                        FP[detection_idx] = 1
                else:
                    FP[detection_idx] = 1
            
            TP_cumsum = torch.cumsum(TP, dim=0)
            FP_cumsum = torch.cumsum(FP, dim=0)
            
            recalls = TP_cumsum / (total_true_bboxes + 1e-6)
            precisions = TP_cumsum / (TP_cumsum + FP_cumsum + 1e-6)
            
            precisions = torch.cat((torch.tensor([1]), precisions))
            recalls = torch.cat((torch.tensor([0]), recalls))
            
            ap = torch.trapz(precisions, recalls)
            average_precisions.append(ap.item())
            
        if not average_precisions:
            return 0.0
            
        return sum(average_precisions) / len(average_precisions)

    def evaluate(self, img_folder, xml_folder):
        # 1. 遞迴讀取所有影像
        img_files = sorted(glob.glob(os.path.join(img_folder, "**", "*.*"), recursive=True))
        img_files = [f for f in img_files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        # 2. 遞迴讀取所有 XML，並建立 {無副檔名檔名: 完整路徑} 的對應字典
        xml_files = glob.glob(os.path.join(xml_folder, "**", "*.xml"), recursive=True)
        xml_dict = {os.path.splitext(os.path.basename(f))[0]: f for f in xml_files}
        
        print(f"Start YOLOv4 mAP Evaluation...")
        print(f"Found {len(img_files)} images and {len(xml_files)} XML annotations.")
        
        all_pred_boxes = [] 
        all_true_boxes = [] 
        
        for idx, img_path in enumerate(tqdm(img_files)):
            filename = os.path.basename(img_path)
            name_no_ext = os.path.splitext(filename)[0]
            
            # 3. 透過檔名從字典中找尋對應的 XML 檔案
            if name_no_ext in xml_dict:
                xml_path = xml_dict[name_no_ext]
                gt_boxes = self.parse_xml_gt(xml_path)
                for box in gt_boxes:
                    all_true_boxes.append([idx] + box) 
            else:
                print(f"Warning: Annotation not found for {filename}")
                continue # 若沒有標註檔則略過這張圖的 mAP 計算
            
            preds = self.detect_image(img_path)
            for p in preds:
                all_pred_boxes.append([idx] + p)
                
        print("Calculating mAP across all classes...")
        mAP = self.compute_map(all_pred_boxes, all_true_boxes)
        
        final_score = mAP * 100
        
        print(f"\n====== YOLO Score (mAP@0.5) ======")
        print(f"✅ mAP: {final_score:.3f}")
        return final_score

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate YOLOv4 mAP Score")
    parser.add_argument("--gen_folder", type=str, required=True, help="生成圖片的資料夾路徑")
    parser.add_argument("--xml_folder", type=str, required=True, help="對應 XML 標註檔的資料夾路徑")
    parser.add_argument("--conf_thres", type=float, default=0.01, help="信心分數閾值 (預設0.01)")
    
    args = parser.parse_args()

    evaluator = YOLOv4_mAP_Evaluator(conf_thres=args.conf_thres)
    evaluator.evaluate(args.gen_folder, args.xml_folder)