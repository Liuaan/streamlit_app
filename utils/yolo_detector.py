import re
import cv2
import numpy as np
from ultralytics import YOLO
from .view_manager import ViewManager
import os

class YOLODetector:
    def __init__(self, model_path, conf_threshold=0.25, nms_threshold=0.45):
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        
        # 加载 YOLO 模型
        self.model = YOLO(model_path)
        
        # 获取模型里的属性作为当前对象类别名
        if hasattr(self.model, 'names'):
            self.class_names = self.model.names
        else:
            self.class_names = {}

    def detect(self, image):
        original_height, original_width = image.shape[:2]
        results = self.model.predict(
            image, 
            conf=self.conf_threshold, 
            iou=self.nms_threshold,
            verbose=False
        )
        
        detections = []
        if results and len(results) > 0 and results[0].obb is not None:
            obb_result = results[0].obb
            
            for i in range(len(obb_result)):
                points_norm = obb_result.xyxyxyxy[i].cpu().numpy().flatten()
                points = [
                    points_norm[0] * original_width, points_norm[1] * original_height,
                    points_norm[2] * original_width, points_norm[3] * original_height,
                    points_norm[4] * original_width, points_norm[5] * original_height,
                    points_norm[6] * original_width, points_norm[7] * original_height
                ]
                
                cx_norm, cy_norm = obb_result.xywhr[i][0], obb_result.xywhr[i][1]
                w_norm, h_norm = obb_result.xywhr[i][2], obb_result.xywhr[i][3]
                
                detection = {
                    'box': points,
                    'confidence': float(obb_result.conf[i]),
                    'class_id': int(obb_result.cls[i]),
                    'center': (int(cx_norm * original_width), int(cy_norm * original_height)),
                    'width': int(w_norm * original_width),
                    'height': int(h_norm * original_height),
                    'angle': float(obb_result.xywhr[i][4])
                }
                detections.append(detection)
        
        return detections

    def get_class_name(self, class_id):
        return self.class_names.get(class_id, f"Class_{class_id}")

    # -------------------------------------------------------------------------
    # 👇 👇 👇 【你要的功能：直接集成在这里！】
    # -------------------------------------------------------------------------
    def get_view_type(self, detections):
        for d in detections:
            cls = d['class_name']
            if cls == 'front_view': return 'front_view'
            if cls == 'top_view': return 'top_view'
            if cls == 'left_view': return 'left_view'
            if cls == 'section_view': return 'section_view'
        return 'unknown'
    
    def parse_all_views(self, detections, ocr_results, parsed_dims):
        vm = ViewManager()

        for det in detections:
            cls_name = det["class_name"]
            bbox = det["bbox"]

            # OCR
            ocr_text = get_ocr_near_bbox(ocr_results, bbox)
            view_id = extract_view_id_from_ocr(ocr_text)

            # 轮廓
            outer, inner_holes = self.get_contours_in_view(det, detections)

            # 分类添加视图
            if cls_name == "front_view":
                vm.add_view(
                    view_id="main",
                    view_type="front_view",
                    outer=outer,
                    inners=inner_holes,
                    dims=parsed_dims,
                    parent_id=None
                )

            elif cls_name == "section_view":
                vm.add_view(
                    view_id=view_id,
                    view_type="section_view",
                    outer=outer,
                    inners=inner_holes,
                    parent_id="main"
                )

            elif cls_name == "top_view":
                vm.add_view(
                    view_id=view_id,
                    view_type="top_view",
                    outer=outer,
                    inners=inner_holes,
                    parent_id="main"
                )

            elif cls_name == "left_view":
                vm.add_view(
                    view_id=view_id,
                    view_type="left_view",
                    outer=outer,
                    inners=inner_holes,
                    parent_id="main"
                )

        return vm

    def get_contours_in_view(self, view_det, all_detections):
        """将质心落在视图 OBB 内的 outer_contour / inner_hole 关联到该视图。"""
        box = view_det.get("box")
        if not box or len(box) < 8:
            return None, []
        xs = [box[i] for i in range(0, 8, 2)]
        ys = [box[i] for i in range(1, 8, 2)]
        vx1, vx2 = min(xs), max(xs)
        vy1, vy2 = min(ys), max(ys)
        outer = None
        inners = []
        for d in all_detections:
            cn = d.get("class_name", "")
            bx = d.get("box")
            if not bx or len(bx) < 8:
                continue
            cx = sum(bx[i] for i in range(0, 8, 2)) / 4.0
            cy = sum(bx[i] for i in range(1, 8, 2)) / 4.0
            if not (vx1 <= cx <= vx2 and vy1 <= cy <= vy2):
                continue
            if cn == "outer_contour":
                outer = d
            elif cn == "inner_hole":
                inners.append(d)
        return outer, inners

    # 轮廓分类：外轮廓 / 内孔 / 键槽 / 轴段
    # -------------------------------------------------------------------------
    def classify_shapes(self, detections):
        shapes = {
            "outer": None,
            "inner_holes": [],
            "radial_holes": [],
            "keyways": [],
            "segments": []
        }
        for d in detections:
            c = d["class_name"]
            if c == "outer_contour":
                shapes["outer"] = d
            elif c == "inner_hole":
                shapes["inner_holes"].append(d)
            elif c == "radial_hole":
                shapes["radial_holes"].append(d)
            elif c == "keyway_profile":
                shapes["keyways"].append(d)
            elif c == "segment_contour":
                shapes["segments"].append(d)
        return shapes

    def get_rotate_axis_y(self, outer):
        if not outer:
            return 0
        ys = [outer["box"][1], outer["box"][3], outer["box"][5], outer["box"][7]]
        axis_y = (min(ys) + max(ys)) / 2  
        return axis_y
# -----------------------------------------------------------------------------
# 【你原来的保存函数】我也帮你保留了
# -----------------------------------------------------------------------------
def convert_obb_to_dota_format(detections, image_name, output_dir, class_names):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    class_detections = {}
    for det in detections:
        cls_id = det['class_id']
        if cls_id not in class_detections:
            class_detections[cls_id] = []
        class_detections[cls_id].append(det)
    
    for cls_id, dets in class_detections.items():
        class_name = class_names.get(cls_id, f"class_{cls_id}")
        output_file = os.path.join(output_dir, f"Task1_{class_name}.txt")
        
        with open(output_file, 'a') as f:
            for det in dets:
                points = det['box']
                score = det['confidence']
                line = f"{image_name} {score:.6f} " + " ".join(f"{p:.2f}" for p in points) + "\n"
                f.write(line) 

def extract_view_id_from_ocr(ocr_text):
    text = ocr_text.strip().upper()
    match = re.search(r'([A-Z]-[A-Z])', text)
    if match:
        return match.group(1)

    if "俯视图" in text:
        return "top_view"
    if "左视图" in text:
        return "left_view"
    if "右视图" in text:
        return "right_view"
    return "unknown_view"

def get_ocr_near_bbox(ocr_results, bbox, expand=20):
    x1, y1, x2, y2 = bbox
    nearby = []
    for ocr in ocr_results:
        ox1, oy1, ox2, oy2 = ocr["bbox"]
        if (x1-expand <= ox1 <= x2+expand and
            y1-expand <= oy1 <= y2+expand):
            nearby.append(ocr["text"])
    return " ".join(nearby)