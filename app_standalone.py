import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import onnxruntime as ort
import os
import sys

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)

# COCO类别名，显示用
COCO_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

class OBBApp:
    def __init__(self, root):
        self.root = root
        self.root.title("机械图纸OBB旋转框检测工具")
        self.root.geometry("1200x700")

        self.model_path = resource_path(os.path.join("models", "yolo11n-obb.onnx"))
        self.detector = self.load_model()

        self.img = None
        self.img_display = None

        # 界面
        self.frame_btn = tk.Frame(root)
        self.frame_btn.pack(pady=5)

        self.btn_open = tk.Button(self.frame_btn, text="打开图片", command=self.open_img)
        self.btn_open.grid(row=0, column=0, padx=5)

        self.btn_detect = tk.Button(self.frame_btn, text="开始检测", command=self.detect)
        self.btn_detect.grid(row=0, column=1, padx=5)

        self.label_img = tk.Label(root)
        self.label_img.pack()

        self.label_info = tk.Label(root, text="检测结果：无", justify=tk.LEFT, font=("Arial", 10))
        self.label_info.pack(pady=5)

    def load_model(self):
        try:
            print(f"模型路径: {self.model_path}")
            print(f"文件存在: {os.path.exists(self.model_path)}")
            
            if not os.path.exists(self.model_path):
                messagebox.showerror("错误", f"模型找不到！\n{self.model_path}")
                return None
                
            session = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
            # 打印输出shape，确认
            input_shape = session.get_inputs()[0].shape
            output_shape = session.get_outputs()[0].shape
            print(f"输入shape: {input_shape}")
            print(f"输出shape: {output_shape}")
            
            messagebox.showinfo("成功", f"✅ OBB模型加载成功！\n输出shape: {output_shape}")
            return session
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {str(e)}")
            return None

    def open_img(self):
        path = filedialog.askopenfilename(filetypes=[("图片", "*.png;*.jpg;*.jpeg")])
        if not path:
            return
        self.img = cv2.imread(path)
        self.show_img(self.img)

    def show_img(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        max_size = 900
        if h > max_size:
            scale = max_size / h
            img_rgb = cv2.resize(img_rgb, (int(w*scale), int(h*scale)))
        self.img_display = ImageTk.PhotoImage(Image.fromarray(img_rgb))
        self.label_img.config(image=self.img_display)

    def detect(self):
        if self.img is None:
            messagebox.showwarning("提示", "请先加载图片")
            return
        if self.detector is None:
            messagebox.showwarning("提示", "模型未加载")
            return

        img = self.img.copy()
        h, w = img.shape[:2]
        input_size = 640
        
        # 预处理：BGR转RGB，归一化
        img_in = cv2.resize(img, (input_size, input_size))
        img_in = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
        img_in = img_in.astype(np.float32) / 255.0
        img_in = img_in.transpose(2, 0, 1)[np.newaxis, ...]

        # 推理
        outs = self.detector.run(None, {self.detector.get_inputs()[0].name: img_in})
        pred = outs[0][0]  # shape: (86, 8400) 官方80类OBB输出！
        print(f"预测shape: {pred.shape}")
        
        # 转置：(8400, 86)，每个框一行
        pred = pred.T

        results = []
        scale_w = w / input_size
        scale_h = h / input_size

        # 解析每个框
        for p in pred:
            try:
                # 前5个：cx, cy, w, h, angle
                cx, cy, bw, bh, angle = p[0], p[1], p[2], p[3], p[4]
                # 后面80个：80类的置信度
                cls_scores = p[5:]
                # 找最大的类
                cls_id = np.argmax(cls_scores)
                conf = cls_scores[cls_id]
                
                if conf < 0.25:  # 正常阈值
                    continue

                # 坐标还原
                cx = cx * scale_w
                cy = cy * scale_h
                bw = bw * scale_w
                bh = bh * scale_h
                angle = angle * 180 / np.pi

                # 画旋转框
                rect = ((cx, cy), (bw, bh), angle)
                box = cv2.boxPoints(rect)
                box = np.int32(box)
                cv2.drawContours(img, [box], -1, (0,255,0), 2)

                cls_name = COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else f"cls{cls_id}"
                cv2.putText(img, f"{cls_name} {conf:.2f}", 
                            (int(cx)-40, int(cy)-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)
                results.append(f"{cls_name} | 置信度：{conf:.2f} | 宽：{bw:.1f} | 高：{bh:.1f} | 角度：{angle:.1f}°")
            except Exception as e:
                print(f"解析错误: {e}")
                continue
        
        self.show_img(img)
        if results:
            self.label_info.config(text="\n".join(results[:10]))
            messagebox.showinfo("完成", f"✅ 检测到 {len(results)} 个目标！")
        else:
            self.label_info.config(text="未检测到目标")
            messagebox.showwarning("提示", "未检测到目标")

if __name__ == "__main__":
    root = tk.Tk()
    app = OBBApp(root)
    root.mainloop()