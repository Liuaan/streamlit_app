import cv2
import numpy as np

def draw_results(image_path, dimensions, save_path="result.jpg"):
    img = cv2.imread(image_path)
    for dim in dimensions:
        x1, y1, x2, y2 = dim["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

        label = f"{dim['class_name']}: {dim['value']}"
        cv2.putText(
            img, label, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 0, 0), 2
        )

    cv2.imwrite(save_path, img)
    print(f"✅ 可视化结果已保存：{save_path}")