import cv2
import numpy as np
from PIL import Image

def crop_single_box(img, bbox):
    x1, y1, x2, y2 = bbox
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = max(0, int(x2))
    y2 = max(0, int(y2))

    crop_img = img[y1:y2, x1:x2]
    return crop_img

def crop_target_classes(img, yolo_results, target_classes):
    crop_list = []

    for res in yolo_results:
        class_name = res["class_name"]
        bbox = [res["x1"], res["y1"], res["x2"], res["y2"]]

        if class_name in target_classes:
            crop_img = crop_single_box(img, bbox)
            crop_list.append({
                "class_name": class_name,
                "bbox": bbox,
                "crop_img": crop_img
            })

    return crop_list