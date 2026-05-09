import math
import numpy as np
import cv2

class GeometryMatcher:
    def __init__(self, yolo_contours, img_shape):
        # 接收 YOLO 轮廓，不是 OpenCV 轮廓！
        self.yolo_contours = yolo_contours
        self.h, self.w = img_shape[:2]

    # -------------------------------------------------------------------------
    # 尺寸线 与 箭头配对
    # -------------------------------------------------------------------------
    def match_dimension_arrows(self, detections, max_dist=25):
        dim_lines = []
        arrows = []

        for d in detections:
            cls = d['class_name']

            # 你的真实类别名称（完全匹配你的训练集）
            if cls in ['linear_dim', 'diameter_dim', 'angle_dim', 'chamfer_mark']:
                dim_lines.append(d)
            elif cls == 'arrow':
                arrows.append(d)

        matched = []
        for dim in dim_lines:
            cx, cy = dim['center']
            arr_list = []

            for arr in arrows:
                acx, acy = arr['center']
                dist = np.hypot(cx - acx, cy - acy)
                if dist < max_dist:
                    arr_list.append((dist, arr))

            arr_list = sorted(arr_list)[:2]
            if len(arr_list) == 2:
                matched.append({
                    'dim_line': dim,
                    'arrows': [a[1] for a in arr_list]
                })
        return matched

    # -------------------------------------------------------------------------
    # 尺寸绑定 OCR
    # -------------------------------------------------------------------------
    def bind_ocr_to_dimensions(self, matched_dims, ocr_results, max_dist=35):
        for dim_group in matched_dims:
            dim = dim_group['dim_line']
            cx, cy = dim['center']
            best_text = None
            best_dist = 9999

            for ocr in ocr_results:
                ocx, ocy = ocr['center']
                text = ocr['text']
                dist = np.hypot(cx - ocx, cy - ocy)
                if dist < best_dist and dist < max_dist:
                    best_dist = dist
                    best_text = text

            dim_group['value'] = best_text
        return matched_dims

    # -------------------------------------------------------------------------
    # 【核心】尺寸 → 绑定 YOLO 轮廓（修复版！）
    # -------------------------------------------------------------------------
    def _get_dim_center(self, dim_item):
        if 'center' in dim_item:
            return dim_item['center']
        if 'dim_line' in dim_item:
            return dim_item['dim_line']['center']
        bbox = dim_item.get('bbox')
        if bbox and len(bbox) >= 4:
            x1, y1, x2, y2 = bbox[:4]
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        return (0, 0)

    def match_dimension_to_contour(self, dim_item):
        dim_x, dim_y = self._get_dim_center(dim_item)

        best_contour = None
        best_dist = float('inf')

        for cnt in self.yolo_contours:
            cx, cy = cnt['center']
            dist = math.hypot(dim_x - cx, dim_y - cy)

            if dist < best_dist:
                best_dist = dist
                best_contour = cnt

        dim_item['matched_contour'] = best_contour
        dim_item['distance'] = best_dist
        return dim_item

    def batch_match(self, dim_groups):
        return [self.match_dimension_to_contour(dg) for dg in dim_groups]

    # -------------------------------------------------------------------------
    # 从 YOLO bbox 解析圆
    # -------------------------------------------------------------------------
    def parse_circle_from_bbox(self, bbox):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        diameter = max(w, h)
        radius = diameter / 2
        return {
            'center': (cx, cy),
            'diameter': diameter,
            'radius': radius
        }

    # -------------------------------------------------------------------------
    # OpenCV 轮廓中心（保留备用，但不用于 YOLO 结果）
    # -------------------------------------------------------------------------
    def _get_contour_center(self, cnt):
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            x, y, w, h = cv2.boundingRect(cnt)
            return x + w // 2, y + h // 2
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return cx, cy