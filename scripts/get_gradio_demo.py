import gradio as gr
import numpy as np
import cv2
from layout_diffusion.util import fix_seed
import pandas as pd
import xml.etree.ElementTree as ET
import xml.dom.minidom
import os
import glob
import time

def get_demo(layout_to_image_generation_fn, cfg, model_fn, noise_schedule):
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255), (128, 0, 0), (0, 128, 0),
              (0, 0, 128), (128, 128, 0), (0, 128, 128), (128, 0, 128), (64, 0, 0), (0, 64, 0), (0, 0, 64)]

    def process_uploaded_xml(file_input, max_rows=10):
        if file_input is None:
            return None, 123456
        
        try:
            if hasattr(file_input, 'name'):
                xml_path = file_input.name 
            else:
                xml_path = file_input 

            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # 解析 Seed
            extracted_seed = 123456 
            try:
                filename_node = root.find('filename')
                if filename_node is not None and filename_node.text:
                    filename_text = filename_node.text
                    name_no_ext = os.path.splitext(filename_text)[0]
                    parts = name_no_ext.split('_')
                    if parts[-1].isdigit():
                        extracted_seed = int(parts[-1])
            except Exception as e:
                pass

            # 解析尺寸與物件
            size_node = root.find('size')
            if size_node is not None:
                orig_w = float(size_node.find('width').text)
                orig_h = float(size_node.find('height').text)
            else:
                orig_w = 2048.0 
                orig_h = 1024.0
            
            layout_data = [[0, 'image', 0.0, 0.0, 1.0, 1.0]]
            candidates = []
            objects = root.findall('object')
            for obj in objects:
                name = obj.find('name').text
                bndbox = obj.find('bndbox')
                
                xmin = float(bndbox.find('xmin').text)
                ymin = float(bndbox.find('ymin').text)
                xmax = float(bndbox.find('xmax').text)
                ymax = float(bndbox.find('ymax').text)
                
                x0 = max(0.0, min(1.0, xmin / orig_w))
                y0 = max(0.0, min(1.0, ymin / orig_h))
                x1 = max(0.0, min(1.0, xmax / orig_w))
                y1 = max(0.0, min(1.0, ymax / orig_h))
                
                area = (x1 - x0) * (y1 - y0)
                if area < 0.001: continue
                candidates.append({'name': name, 'coords': [x0, y0, x1, y1], 'area': area})
            
            candidates.sort(key=lambda x: x['area'], reverse=True)
            
            slots_available = max_rows - len(layout_data)
            selected_candidates = candidates[:slots_available]
            
            current_idx = len(layout_data)
            for item in selected_candidates:
                layout_data.append([current_idx, item['name']] + item['coords'])
                current_idx += 1
                
            while len(layout_data) < max_rows:
                layout_data.append([len(layout_data), 'pad', 0.0, 0.0, 0.0, 0.0])
            
            return layout_data, extracted_seed
            
        except Exception as e:
            print(f"XML Parse Error ({file_input}): {e}")
            return None, 123456

    def save_results(image, layout_df, filename_input):
        if image is None: return "Error: No image."
        if not filename_input: return "Error: No filename."

        # 儲存img和xml檔案的folder路徑
        base_img_folder = cfg.sample.base_img_folder
        base_xml_folder = cfg.sample.base_xml_folder
        # 子類別folder (用於Domain Adaptation實驗)
        category = cfg.sample.save_category

        # 組合出最終儲存路徑
        img_folder = os.path.join(base_img_folder, category)
        xml_folder = os.path.join(base_xml_folder, category)
        
        os.makedirs(img_folder, exist_ok=True)
        os.makedirs(xml_folder, exist_ok=True)
        
        save_img_name = f"{filename_input}.png"
        save_img_path = os.path.join(img_folder, save_img_name)
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_img_path, img_bgr)
        
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = category
        ET.SubElement(root, "filename").text = save_img_name
        ET.SubElement(root, "path").text = os.path.abspath(save_img_path)
        
        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = "Unknown"
        
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = "256"
        ET.SubElement(size, "height").text = "256"
        ET.SubElement(size, "depth").text = "3"
        ET.SubElement(root, "segmented").text = "0"
        
        # ignore_classes代表xml中是否要過濾掉特定類別的記錄
        # ignore_classes = ['pad', 'image', 'sky-other', 'tree', 'house', 'pavement', 'wall-other', 'road']
        ignore_classes = ['pad', 'image']
        for idx, row in layout_df.iterrows():
            cls = row['obj_class']
            if cls in ignore_classes: continue
            
            obj_elem = ET.SubElement(root, "object")
            ET.SubElement(obj_elem, "name").text = str(cls)
            ET.SubElement(obj_elem, "pose").text = "Unspecified"
            ET.SubElement(obj_elem, "truncated").text = "0"
            ET.SubElement(obj_elem, "difficult").text = "0"
            bndbox = ET.SubElement(obj_elem, "bndbox")
            
            xmin = max(0, min(256, int(float(row['obj_bbox_x0']) * 256)))
            ymin = max(0, min(256, int(float(row['obj_bbox_y0']) * 256)))
            xmax = max(0, min(256, int(float(row['obj_bbox_x1']) * 256)))
            ymax = max(0, min(256, int(float(row['obj_bbox_y1']) * 256)))
            
            ET.SubElement(bndbox, "xmin").text = str(xmin)
            ET.SubElement(bndbox, "ymin").text = str(ymin)
            ET.SubElement(bndbox, "xmax").text = str(xmax)
            ET.SubElement(bndbox, "ymax").text = str(ymax)
        
        save_xml_path = os.path.join(xml_folder, f"{filename_input}.xml")
        rough_string = ET.tostring(root, 'utf-8')
        reparsed = xml.dom.minidom.parseString(rough_string)
        pretty_xml_as_string = reparsed.toprettyxml(indent="    ")
        if "<?xml" in pretty_xml_as_string:
            pretty_xml_as_string = pretty_xml_as_string.split("?>", 1)[-1]
        lines = pretty_xml_as_string.split('\n')
        final_xml_string = "\n".join([line for line in lines if line.strip()])

        with open(save_xml_path, "w", encoding='utf-8') as f:
            f.write(final_xml_string)
        
        return f"Successfully Saved:\nImage: {save_img_path}\nXML: {save_xml_path}"

    def update_layout_image(custom_layout_dataframe):
        init_layout_image = np.ones((256, 256, 3), dtype=np.uint8) * 255
        bgr_img = cv2.cvtColor(init_layout_image, cv2.COLOR_RGB2BGR)

        print(custom_layout_dataframe)
        for obj_id in range(len(custom_layout_dataframe)):
            obj_class = custom_layout_dataframe['obj_class'][obj_id]
            if obj_class == 'pad':
                continue

            color = colors[obj_id]
            x0, y0, x1, y1 = custom_layout_dataframe['obj_bbox_x0'][obj_id], custom_layout_dataframe['obj_bbox_y0'][obj_id], \
                    custom_layout_dataframe['obj_bbox_x1'][obj_id], custom_layout_dataframe['obj_bbox_y1'][obj_id]

            x0, y0, x1, y1 = int(float(x0) * 256), int(float(y0) * 256), int(float(x1) * 256), int(float(y1) * 256)

            x, y, w, h = x0, y0, x1 - x0, y1 - y0

            cv2.rectangle(bgr_img, (x, y), (x + w, y + h), color, 2)
            text = f"{obj_class}"
            text_w, text_h = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(bgr_img, (x + w - text_w, y + h - 2 * text_h), (x + w, y + h), color, -1)
            cv2.putText(bgr_img, text, (x + w - text_w, y + h - text_h), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        return rgb_img

    def custom_layout_dataframe_to_dict(custom_layout_dataframe):
        obj_bbox = []
        for x0,y0,x1,y1 in zip(custom_layout_dataframe['obj_bbox_x0'],custom_layout_dataframe['obj_bbox_y0']
                ,custom_layout_dataframe['obj_bbox_x1'], custom_layout_dataframe['obj_bbox_y1']):
            obj_bbox.append([float(x0),float(y0),float(x1),float(y1)])
        custom_layout_dict = {
            'num_obj': len(custom_layout_dataframe),
            'obj_class': custom_layout_dataframe['obj_class'],
            'obj_bbox': obj_bbox
        }
        return custom_layout_dict

    def layout_to_image_generation(custom_layout_dataframe, classifier_free_scale, steps, seed):
        if cfg.sample.fix_seed: fix_seed(seed)
        cfg.sample.classifier_free_scale = classifier_free_scale
        cfg.sample.timestep_respacing[0] = str(steps)
        cfg.sample.sample_method = 'dpm_solver'
        
        custom_layout_dict = custom_layout_dataframe_to_dict(custom_layout_dataframe)
        
        start_time = time.time() # 生成影像計時
        
        generated_img = layout_to_image_generation_fn(cfg, model_fn, noise_schedule, custom_layout_dict)
        
        end_time = time.time() # 生成結束計時
        elapsed_time = end_time - start_time
        time_msg = f"Time: {elapsed_time:.2f} sec"
        
        return generated_img, time_msg

    def run_batch_processing(folder_path, classifier_scale, steps):
        if not folder_path or not os.path.exists(folder_path):
            return "Error: Invalid folder path."

        xml_files = glob.glob(os.path.join(folder_path, "*.xml"))
        if not xml_files: return f"No XML files found in {folder_path}"

        log = []
        count = 0
        total = len(xml_files)
        headers = ["obj_id", "obj_class", "obj_bbox_x0","obj_bbox_y0","obj_bbox_x1","obj_bbox_y1"]

        for xml_file in xml_files:
            try:
                layout_data, extracted_seed = process_uploaded_xml(xml_file)
                if layout_data is None: continue
                
                df = pd.DataFrame(layout_data, columns=headers)
                base_filename = os.path.splitext(os.path.basename(xml_file))[0]
                
                generated_img, _ = layout_to_image_generation(df, classifier_scale, steps, extracted_seed)
                generated_img = np.array(generated_img)
                
                save_results(generated_img, df, base_filename)
                
                log.append(f"[{count+1}/{total}] Success: {base_filename} (Seed: {extracted_seed})")
                count += 1
                print(f"Processed {base_filename}")
            except Exception as e:
                log.append(f"[{count+1}/{total}] Failed: {os.path.basename(xml_file)} - {str(e)}")
        return "\n".join(log)

    # UI 介面建立
    with gr.Blocks() as demo:
        gr.Markdown("# LayDABridge")
        
        with gr.Tabs():
            # Tab 1:單張生成
            with gr.TabItem("Single Image Generation"):
                num_obj = 8
                with gr.Row():
                    xml_uploader = gr.File(label="Upload XML File", file_types=[".xml"])
                
                with gr.Row():
                    custom_layout_dataframe = gr.Dataframe(
                        headers=["obj_id", "obj_class", "obj_bbox_x0","obj_bbox_y0","obj_bbox_x1","obj_bbox_y1"],
                        datatype=["number", "str", "number","number","number","number"],
                        row_count=(num_obj + 2, "dynamic"),
                        col_count=(6, "fixed"),
                        interactive=True
                    )
                
                with gr.Row():
                    layout_image = gr.Image(label='Layout Image', shape=(256, 256)).style(width=256, height=256)
                    generated_image = gr.Image(label='Generated Image', shape=(256, 256), interactive=False).style(width=256, height=256)
                
                with gr.Row():
                    update_btn = gr.Button('Update Layout Image')
                    generate_btn = gr.Button('Generate using Layout Image')
                
                with gr.Row():
                    time_output = gr.Textbox(label="Generation Time", interactive=False)

                gr.Markdown("### Save Single Result")
                with gr.Row():
                    filename_input = gr.Textbox(label="Filename", placeholder="e.g., truckXXX_seed (XXX for object ID, seed for random seed)")
                    save_btn = gr.Button("Save Image & XML")
                save_status = gr.Textbox(label="Status")
                
                with gr.Row():
                    classifier_free_scale = gr.Slider(value=1.0, minimum=0.5, maximum=2.0, step=0.1, label='Classifier free scale')
                    steps = gr.Slider(value=25, minimum=25, maximum=200, label='Steps')
                    seed = gr.Number(value=123456, precision=0, label='Seed')

                xml_uploader.upload(fn=process_uploaded_xml, inputs=[xml_uploader], outputs=[custom_layout_dataframe, seed]).success(
                    fn=update_layout_image, inputs=[custom_layout_dataframe], outputs=[layout_image])
                
                update_btn.click(fn=update_layout_image, inputs=[custom_layout_dataframe], outputs=[layout_image])
                
                generate_btn.click(
                    fn=layout_to_image_generation, 
                    inputs=[custom_layout_dataframe, classifier_free_scale, steps, seed], 
                    outputs=[generated_image, time_output]
                )
                
                save_btn.click(fn=save_results, inputs=[generated_image, custom_layout_dataframe, filename_input], outputs=[save_status])

            # Tab 2: 批次處理
            with gr.TabItem("Batch Processing (Folder)"):
                gr.Markdown("### Batch Generate from XML Folder")
                with gr.Row():
                    folder_input = gr.Textbox(
                        label="Input Folder Path",
                        placeholder="e.g., /LayDABridge/Annotations/truck_annotation_folder"
                    )
                    batch_run_btn = gr.Button("Start Batch Processing", variant="primary")

                with gr.Row():
                    batch_scale = gr.Slider(value=1.0, minimum=0.5, maximum=2.0, step=0.1, label='Batch Classifier free scale')
                    batch_steps = gr.Slider(value=25, minimum=25, maximum=200, label='Batch Steps')
                
                batch_log = gr.Textbox(label="Processing Log", lines=20)
                
                batch_run_btn.click(
                    fn=run_batch_processing,
                    inputs=[folder_input, batch_scale, batch_steps],
                    outputs=[batch_log]
                )

        gr.Examples(
            examples=[
                [
                    [[0, 'image', 0.0, 0.0, 1.0, 1.0],
                     [1, 'tree', 0.0, 0.0, 1.0, 0.2750000059604645],
                     [2, 'grass', 0.0, 0.14166666567325592, 1.0, 1.0, ],
                     [3, 'zebra', 0.18989062309265137, 0.23635415732860565, 0.8281093835830688, 0.8176667094230652],
                     [4, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [5, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [6, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [7, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [8, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [9, 'pad', 0.0, 0.0, 0.0, 0.0]],
                    1.0, 25, 3739045
                ],
                [
                    [[0, 'image', 0.0, 0.0, 1.0, 1.0],
                     [1, 'train', 0.09859374910593033, 0.24045585095882416, 0.9391249418258667, 0.8741595149040222],
                     [2, 'pavement', 0.0, 0.49857550859451294, 1.0, 1.0],
                     [3, 'sky-other', 0.0, 0.0, 0.515625, 0.5441595315933228],
                     [4, 'tree', 0.28125, 0.0, 1.0, 0.41310539841651917],
                     [5, 'wall-other', 0.8999999761581421, 0.3817663788795471, 1.0, 0.692307710647583],
                     [6, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [7, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [8, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [9, 'pad', 0.0, 0.0, 0.0, 0.0]],
                    1.0, 25, 7296572
                ],
                [
                    [[0, 'image', 0.0, 0.0, 1.0, 1.0],
                     [1, 'desk-stuff', 0.0, 0.5791666507720947, 1.0, 1.0],
                     [2, 'laptop', 0.001687500043772161, 0.41574999690055847, 0.3943749964237213, 0.9820416569709778],
                     [3, 'window-blind', 0.0, 0.0, 0.25312501192092896, 0.4791666567325592],
                     [4, 'plastic', 0.20000000298023224, 0.05000000074505806, 1.0, 0.7208333611488342],
                     [5, 'wall-concrete', 0.17812499403953552, 0.0, 1.0, 0.5916666388511658],
                     [6, 'keyboard', 0.503531277179718, 0.6351667046546936, 0.9857500195503235, 0.824833333492279],
                     [7, 'tv', 0.39268749952316284, 0.04774999991059303, 0.7415624856948853, 0.4207916557788849],
                     [8, 'light', 0.840624988079071, 0.02083333395421505, 0.925000011920929, 0.42500001192092896],
                     [9, 'pad', 0.0, 0.0, 0.0, 0.0]],
                    1.0, 25, 290
                ],
                [
                    [[0, 'image', 0.0, 0.0, 1.0, 1.0],
                     [1, 'house', 0.0, 0.0, 1.0, 0.275],
                     [2, 'road', 0.0, 0.141, 1.0, 1.0],
                     [3, 'car', 0.1898, 0.3, 0.7, 0.6],
                     [4, 'motorcycle', 0.4, 0.7, 0.95, 0.98],
                     [5, 'person', 0.7, 0.5, 0.85, 0.9],
                     [6, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [7, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [8, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [9, 'pad', 0.0, 0.0, 0.0, 0.0]],
                    1.0, 25, 3739062
                ],
                [
                    [[0, 'image', 0.0, 0.0, 1.0, 1.0],
                     [1, 'house', 0.0, 0.0, 1.0, 0.275],
                     [2, 'road', 0.0, 0.141, 1.0, 1.0],
                     [3, 'truck', 0.1898, 0.2, 0.8, 0.6],
                     [4, 'car', 0.5, 0.55, 0.95, 0.85],
                     [5, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [6, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [7, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [8, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [9, 'pad', 0.0, 0.0, 0.0, 0.0]],
                    1.0, 25, 3739062
                ],
                [
                    [[0, 'image', 0.0, 0.0, 1.0, 1.0],
                     [1, 'house', 0.0, 0.25, 1.0, 0.62],
                     [2, 'road', 0.0, 0.62, 1.0, 1.0],
                     [3, 'bus', 0.18, 0.05, 0.92, 0.87],
                     [4, 'sky-other', 0.0, 0.0, 1.0, 0.45],
                     [5, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [6, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [7, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [8, 'pad', 0.0, 0.0, 0.0, 0.0],
                     [9, 'pad', 0.0, 0.0, 0.0, 0.0]],
                    1.0, 25, 3739062
                ],
            ],
            inputs=[
                custom_layout_dataframe, classifier_free_scale, steps, seed
            ],
            label='Update Layout Using Examples'
        )

    return demo