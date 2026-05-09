import cv2
import torch
import numpy as np
from PIL import Image

# 单张裁剪图 OCR 识别
def donut_ocr_single(img_crop, processor, model, device):
    """
    识别单张裁剪的小图
    :param img_crop: OpenCV BGR 格式图片
    :return: 识别出的文字
    """
    try:
        # 1. OpenCV (BGR) -> PIL (RGB)
        img_rgb = cv2.cvtColor(img_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb).convert("RGB")

        # 2. 预处理（你要的分开逻辑）
        pixel_values = processor(
            pil_img,
            return_tensors="pt"
        ).pixel_values.to(device)

        # 3. 推理
        with torch.no_grad():
            outputs = model.generate(
                pixel_values,
                max_length=50,
                early_stopping=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id
            )

        # 4. 解码文字
        text = processor.decode(
            outputs[0],
            skip_special_tokens=True  # 修复拼写错误
        )
        return text.strip()

    except Exception as e:
        return ""



# 批量 OCR 识别
def donut_ocr_batch(crop_list, processor, model, device):
    results = []

    for item in crop_list:
        class_name = item["class_name"]
        bbox = item["bbox"]
        crop_img = item["crop_img"]

        # 调用单张识别
        text = donut_ocr_single(crop_img, processor, model, device)

        results.append({
            "class_name": class_name,
            "bbox": bbox,
            "text": text
        })

    return results