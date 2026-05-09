import cv2
import numpy as np

# 机械图纸类别映射
CLASS_NAMES = {
    0: "front_view",      # 主视图/全剖视图
    1: "top_view",        # 俯视图
    2: "left_view",       # 左视图
    3: "section_view",    # 局部剖视图
    4: "detail_view",     # 局部放大/细节视图
    5: "outer_contour",   #齿轮的主视图、侧视图外轮廓
    6: "inner_hole",         # 内孔标注
    7: "radial_hole",         # 径向通孔/油孔轮廓
    8: "keyway_profile",        # 键槽/ 花键 / 扁位轮廓
    9: "segment_contour",      # 各轴段 / 轮毂段轮廓
    10: "gear_teeth_contour",     # 齿轮齿形轮廓
    11: "linear_dim",                 # 线性长度尺寸
    12: "diameter_dim",            # 直径 / 孔径尺寸
    13: "angle_dim",                # 角度尺寸
    14: "chamfer_mark",            # 倒角标注
    15: "roughness_mark",        # 表面粗糙度标注
    16: "datum_mark",              # 基准标注
    17: "geometric_tolerance",     # 形位公差标注
    18: "material_text",           # 材质标注
    19: "heat_treat_text",         # 热处理标注
    20: "quantity_text",         # 数量标注
    21: "title_block",          # 标题栏 / 表格区域
    22: "tolerance_note",      # 未注公差说明文本
    23: "part_name",         # 零件名称
    24: "hardness",          # 硬度标注
}

def draw_detections(image, detections):
    """
    绘制检测结果，支持 OBB 旋转框
    detections 格式：[{'box': [x1,y1,x2,y2,x3,y3,x4,y4], 'confidence': 0.9, 'class_id': 0, ...}]
    """
    img_copy = image.copy()
    
    for det in detections:
        # 获取四个角点（OBB 格式）
        points = det.get('box')
        
        if points and len(points) == 8:
            # OBB 格式：8个坐标值表示四个角点
            pts = np.array(points, dtype=np.int32).reshape(4, 2)
            cv2.polylines(img_copy, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            
            # 计算标注位置（取第一个角点）
            x1, y1 = pts[0]
        else:
            # 兼容旧的 xyxy 格式
            x1, y1, x2, y2 = det['box'][:4]
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 绘制标签
        cls_name = CLASS_NAMES.get(det['class_id'], f'class_{det["class_id"]}')
        conf = det['confidence']
        label = f"{cls_name}: {conf:.2f}"
        
        # 获取标签尺寸并绘制背景
        (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(img_copy, (x1, y1 - label_h - 5), (x1 + label_w, y1), (0, 255, 0), -1)
        cv2.putText(img_copy, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    return img_copy


def get_statistics(detections):
    """统计各类别检测数量"""
    stats = {}
    for det in detections:
        cls_name = CLASS_NAMES.get(det['class_id'], 'unknown')
        stats[cls_name] = stats.get(cls_name, 0) + 1
    return stats


def format_obb_output(results):
    """将 Ultralytics OBB 输出转换为统一格式"""
    detections = []
    
    if results and hasattr(results[0], 'obb') and results[0].obb is not None:
        obb_data = results[0].obb
        
        for i in range(len(obb_data)):
            # 获取四个角点坐标（已归一化，需转换到原始图像尺寸）
            points = obb_data.xyxyxyxy[i].cpu().numpy().flatten()
            # 注意：这里 points 是归一化坐标，实际使用时需要乘以图像尺寸
            
            detections.append({
                'box': points.tolist(),
                'confidence': float(obb_data.conf[i]),
                'class_id': int(obb_data.cls[i]),
                'center': [float(obb_data.xywhr[i][0]), float(obb_data.xywhr[i][1])],
                'width': float(obb_data.xywhr[i][2]),
                'height': float(obb_data.xywhr[i][3]),
                'angle': float(obb_data.xywhr[i][4])
            })
    
    return detections