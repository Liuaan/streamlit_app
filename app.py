import streamlit as st
import cv2
import torch
import numpy as np
import os

# transformers 相关导入
from transformers import DonutProcessor, VisionEncoderDecoderModel

# PythonOCC 核心导入
from OCC.Core.gp import gp_Pnt, gp_Ax1, gp_Dir, gp_Vec
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeRevol, BRepPrimAPI_MakePrism
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Shell

# 工具类全导入
from utils.yolo_detector import YOLODetector
from utils.visualization import draw_detections, CLASS_NAMES
from utils.view_manager import ViewManager
from utils.dimension_parser import parse_all_dimensions
from utils.crop_utils import crop_target_classes
from utils.donut_predict import donut_ocr_batch
from utils.coordinate_mapper import CoordinateMapper
from utils.cost_parser import calculate_material_cost
from utils.size_match import GeometryMatcher
from utils.shape_match import classify_single_part_from_drawing
from utils.ocr_geometry import estimate_area_volume_mm


def sort_dimensions_by_position(parsed_dims):
    return sorted(
        parsed_dims,
        key=lambda item: (item["bbox"][1], item["bbox"][0])
    )


MODEL_SAVE_PATH = r"./models/donut_model"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

st.set_page_config(
    page_title="机械图纸智能检测系统",
    page_icon="📐",
    layout="wide"
)

st.title("📐 机械图纸智能检测系统")
st.markdown("基于 YOLOv11-OBB + Donut-OCR + 几何匹配 | 尺寸绑定轮廓 | 体积重量计算")

# 侧边栏配置
with st.sidebar:
    st.header("⚙️ 配置")
    model_options = {
        "YOLOv11-obb 旋转检测": "models/yolo11n-obb.onnx",
    }
    selected_model = st.selectbox("选择模型", list(model_options.keys()))
    model_path = model_options[selected_model]
    conf_threshold = st.slider("置信度阈值", 0.0, 1.0, 0.25, 0.05)
    nms_threshold = st.slider("NMS 阈值", 0.0, 1.0, 0.45, 0.05)
    st.divider()
    st.header("🔤 OCR 配置")
    enable_ocr = st.checkbox("✅ 启用 OCR 识别尺寸", value=True)
    st.divider()
    st.header("📏 基础设置")
    ocr_thickness_mm = st.number_input(
        "OCR体积：板厚或缺省轴向 (mm)",
        value=10.0,
        min_value=0.1,
        max_value=500.0,
        step=0.5,
        help="盘/板类体积=面积×该厚度；缺长度时圆柱体积也用到此占位",
    )
    unit_price_mm = st.number_input(
        "材料单价 (元/kg)",
        value=8.5,
        min_value=0.1,
        max_value=200.0,
    )
    st.divider()
    st.header("📦 放料余量（动态适配）")
    margin_placeholder = st.empty()
    part_type_cat = "unknown"

# ------------------- 模型加载函数 -------------------
@st.cache_resource
def load_yolo_model(model_path, conf_threshold, nms_threshold):
    """加载 YOLO 模型"""
    try:
        return YOLODetector(model_path, conf_threshold, nms_threshold)
    except Exception as e:
        st.error(f"YOLO模型加载失败: {e}")
        return None

@st.cache_resource
def load_donut_model():
    """加载 Donut-OCR 模型"""
    try:
        model_path = "./models/donut_model"
        os.makedirs(model_path, exist_ok=True)

        pretrained_name = "naver-clova-ix/donut-base-finetuned-cord-v2"
        
        # 检查模型文件是否存在
        if os.path.exists(os.path.join(model_path, "config.json")):
            print("✅ 从本地加载 Donut 模型...")
            processor = DonutProcessor.from_pretrained(model_path, local_files_only=True)
            model = VisionEncoderDecoderModel.from_pretrained(model_path, local_files_only=True)
        else:
            print("🔽 首次下载 Donut 模型并保存到本地...")
            processor = DonutProcessor.from_pretrained(pretrained_name)
            model = VisionEncoderDecoderModel.from_pretrained(pretrained_name)
            
            # 保存到本地，下次不用下载
            processor.save_pretrained(model_path)
            model.save_pretrained(model_path)
            print("✅ 模型已保存到本地，后续加载更快！")
            
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        if torch.cuda.is_available():
            model = model.half()
        return processor, model, device
    except Exception as e:
        st.error(f"Donut 模型加载/下载失败: {str(e)}")
        raise e

# ------------------- 页面主逻辑 -------------------
col1, col2 = st.columns(2)
uploaded_file = st.file_uploader("上传机械图纸", type=["jpg", "jpeg", "png", "bmp"])

# 初始化会话状态
if 'models_initialized' not in st.session_state:
    st.session_state.models_initialized = False
    st.session_state.detector = None
    st.session_state.ocr_processor = None
    st.session_state.ocr_model = None
    st.session_state.ocr_device = None

# 主处理逻辑：只要上传了文件，就进入流程
if uploaded_file is not None:
    
    # 1. 模型加载阶段（懒加载）
    if not st.session_state.models_initialized:
        with st.spinner("🚀 系统正在启动中...正在加载AI模型（约需10-30秒）"):
            try:
                # --- 加载 YOLO 模型 ---
                detector = None
                if os.path.exists(model_path):
                    detector = load_yolo_model(model_path, conf_threshold, nms_threshold)
                else:
                    st.error(f" 模型文件不存在: {model_path}")
                    st.stop()

                # --- 加载 Donut 模型 ---
                ocr_processor, ocr_model, ocr_device = None, None, None
                if enable_ocr:
                    # 显式检查文件，给出更友好的提示
                    donut_path = "./models/donut_model"
                    if not os.path.exists(donut_path):
                        st.info("📦 首次运行：正在从 HuggingFace 下载 Donut-OCR 模型 (约几百MB)...")
                        st.info("这可能需要几分钟，请耐心等待，不要刷新页面...")
                        # 强制重新加载模型
                        ocr_processor, ocr_model, ocr_device = load_donut_model()
                    else:
                        ocr_processor, ocr_model, ocr_device = load_donut_model()
                else:
                    st.sidebar.info("🔘 OCR 功能已禁用")

                # --- 保存到会话状态 ---
                st.session_state.detector = detector
                st.session_state.ocr_processor = ocr_processor
                st.session_state.ocr_model = ocr_model
                st.session_state.ocr_device = ocr_device
                st.session_state.models_initialized = True
                
                st.success("✅ 模型加载成功，开始处理图纸...")

            except Exception as e:
                st.error(f"模型加载出错: {e}")
                st.stop()

    # 2. 图像处理阶段（使用已加载的模型）
    # 读取原图
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    with col1:
        st.subheader("📷 原始图纸")
        st.image(img_rgb, use_container_width=True)

    # --- 使用 session_state 中的模型 ---
    detector = st.session_state.detector
    ocr_processor = st.session_state.ocr_processor
    ocr_model = st.session_state.ocr_model
    ocr_device = st.session_state.ocr_device 
    
    with st.spinner("🔍 目标检测中..."):
        detections = detector.detect(img)
        for det in detections:
            det["class_name"] = CLASS_NAMES.get(det["class_id"], "dim")
            pts = det["box"]
            xs = [pts[i] for i in range(0, 8, 2)]
            ys = [pts[i] for i in range(1, 8, 2)]
            det["bbox"] = [min(xs), min(ys), max(xs), max(ys)]

        # 绘制检测结果
        result_img = draw_detections(img, detections)
        result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        with col2:
            st.subheader("✅ 检测结果")
            st.image(result_img_rgb, use_container_width=True)

    # 3. 后续处理逻辑 (保持不变) ...
    # 2. 组装YOLO结果格式
    yolo_format_list = []
    for det in detections:
        yolo_format_list.append({
            "class_name": CLASS_NAMES.get(det["class_id"], "dim"),
            "x1": int(det["box"][0]),
            "y1": int(det["box"][1]),
            "x2": int(det["box"][2]),
            "y2": int(det["box"][3])
        })

    # 3. 裁剪 + Donut OCR
    target_classes = ["diameter_dim", "linear_dim", "inner_hole"]
    crop_list = crop_target_classes(img, yolo_format_list, target_classes)
    recognized = []
    
    if enable_ocr and ocr_processor and ocr_model:
        with st.spinner("📝 OCR 识别中..."):
            recognized = donut_ocr_batch(crop_list, ocr_processor, ocr_model, ocr_device)
    else:
        st.warning("⚠️ OCR 未启用或模型加载失败")

    # 4. 尺寸解析
    parsed_dims = parse_all_dimensions(recognized)
    parsed_dims = sort_dimensions_by_position(parsed_dims)

    # 5. 几何轮廓匹配
    part_class = None
    vm = ViewManager()
    try:
        view_type = detector.get_view_type(detections)
        shapes = detector.classify_shapes(detections)
        outer = shapes.get("outer")
        inner_holes = shapes.get("inner_holes", [])
        vm = detector.parse_all_views(detections, recognized, parsed_dims)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        geo_matcher = GeometryMatcher(detections, img.shape)
        part_class = classify_single_part_from_drawing(contours)
        matched_result = geo_matcher.batch_match(parsed_dims)
    except Exception as e:
        st.error(f"几何处理错误: {e}")
        part_class = None
        matched_result = [{"distance": 0} for _ in parsed_dims]

    # 6. 像素 → 毫米坐标映射
    pixel_per_mm = 5.0
    mapper = CoordinateMapper(pixel_per_mm=pixel_per_mm)
    for item in parsed_dims:
        item["bbox_mm"] = [
            mapper.pixel_to_mm(item["bbox"][0]),
            mapper.pixel_to_mm(item["bbox"][1]),
            mapper.pixel_to_mm(item["bbox"][2]),
            mapper.pixel_to_mm(item["bbox"][3])
        ]

    # 7. 面积 & 体积计算
    _pcode = (part_class.get("part_class_code", "irregular_class") if part_class else "irregular_class")
    cylinder_codes = {"shaft_class", "sleeve_class", "gear_class", "disk_class"}
    rect_codes = {"box_class", "irregular_class"}

    with margin_placeholder.container():
        if _pcode in cylinder_codes:
            part_type_cat = "cylinder"
            st.subheader("🔘 圆柱类放料余量")
            margin_diam = st.number_input("直径余量 (mm)", value=5.0, min_value=0.0, max_value=100.0, step=0.5)
            margin_len = st.number_input("长度余量 (mm)", value=5.0, min_value=0.0, max_value=100.0, step=0.5)
        elif _pcode in rect_codes:
            part_type_cat = "rectangle"
            st.subheader("⬜ 矩形类放料余量")
            margin_len = st.number_input("长度余量 (mm)", value=5.0, min_value=0.0, max_value=100.0, step=0.5)
            margin_wid = st.number_input("宽度余量 (mm)", value=5.0, min_value=0.0, max_value=100.0, step=0.5)
            margin_hgt = st.number_input("高度余量 (mm)", value=5.0, min_value=0.0, max_value=100.0, step=0.5)
        else:
            part_type_cat = "unknown"
            st.info("未识别零件类型，暂不显示放料余量")

    # 调用计算函数（注意：这里需要确保变量定义，如果报错请检查函数参数）
    try:
        net_area_mm2, volume_mm3, margin_vol_mm3, ocr_geom_note = estimate_area_volume_mm(
            parsed_dims,
            _pcode,
            thickness_mm=ocr_thickness_mm,
            margin_diam=margin_diam if 'margin_diam' in locals() else 0.0,
            margin_len=margin_len if 'margin_len' in locals() else 0.0,
            margin_wid=margin_wid if 'margin_wid' in locals() else 0.0,
            margin_hgt=margin_hgt if 'margin_hgt' in locals() else 0.0
        )
        vol_weight, cost = calculate_material_cost(
            margin_vol_mm3,
            material_type="45#",
            unit_price_mm=unit_price_mm
        )
    except Exception as e:
        st.error(f"计算错误: {e}")
        net_area_mm2, volume_mm3, margin_vol_mm3, vol_weight, cost = 0,0,0,0,0
        ocr_geom_note = "计算失败"

    # ========== 展示全部结果 ==========
    st.divider()
    st.subheader("📊 尺寸解析结果（已排序+轮廓绑定）")
    if not parsed_dims:
        st.info("未识别到尺寸标注")
    else:
        for idx, dim in enumerate(parsed_dims, 1):
            match_info = matched_result[idx-1]
            with st.expander(f"【{idx}】{dim['class_name']} | {dim['text']}"):
                st.write(f"原图文本：{dim['text']}")
                st.write(f"计算数值：{dim['value']} mm")
                st.write(f"像素框：{dim['bbox']}")
                st.write(f"图纸坐标(mm)：{[round(x,2) for x in dim['bbox_mm']]}")
                st.write(f"匹配轮廓距离：{match_info['distance']:.2f} px")

    # 体积重量展示
    st.divider()
    st.subheader("⚙️ 零件形状/体积/重量/预估成本")
    if part_class is not None:
        st.write(f"形状：{part_class['part_class_code']} | {part_class['part_class_name']}")
    else:
        st.write("形状：未识别")
    st.write(f"体积(OCR): {volume_mm3:.4f} mm³")
    st.write(f"放料余量体积(OCR): {margin_vol_mm3:.4f} mm³")
    st.write(f"毛胚重量：{vol_weight:.4f} kg")
    st.write(f"放料成本：{cost:.4f} r")
    st.caption(ocr_geom_note)
    st.markdown("---")