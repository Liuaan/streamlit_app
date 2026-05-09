import cv2
import numpy as np

from utils.ocr_geometry import estimate_area_volume_mm

# 成本核算：这里不能有 cv2 / 裁剪 / 图像代码！

def calculate_material_cost(margin_vol_mm3, material_type="45#", unit_price_mm=None):
    # 密度单位：kg/mm³
    # 价格单位：元/kg
    material_data = {
        "GCr15":       {"density": 7.85e-6, "price": 18.5},
        "45#":         {"density": 7.85e-6, "price": 8.5},
        "42CrMo":      {"density": 7.85e-6, "price": 11.5},
        "3Cr13":       {"density": 7.75e-6, "price": 22.0},
        "4Cr13":       {"density": 7.75e-6, "price": 24.0},
        "SKD11":       {"density": 7.85e-6, "price": 38.0},
        "Cr12MoV":     {"density": 7.85e-6, "price": 26.0},
        "Cr12":        {"density": 7.85e-6, "price": 22.0},
        "9Cr18Mo":     {"density": 7.70e-6, "price": 65.0},
        "40Cr":        {"density": 7.85e-6, "price": 10.5},
        "SKD51":       {"density": 7.85e-6, "price": 45.0},
        "SKD61":       {"density": 7.85e-6, "price": 42.0},
        "304":         {"density": 7.93e-6, "price": 24.0},
        "316":         {"density": 7.98e-6, "price": 32.0},
        "201":         {"density": 7.90e-6, "price": 16.0},
        "303":         {"density": 7.93e-6, "price": 26.0},
        "6061":        {"density": 2.70e-6, "price": 28.0},
    }

    mat = material_data.get(material_type, material_data["45#"])
    density = mat["density"]

   
    if unit_price_mm is not None:
        per_price = unit_price_mm
    else:
        per_price = mat["price"]

    vol_weight = margin_vol_mm3 * density     #单位是 kg
    cost = vol_weight * per_price         #单位是 r

    return round(vol_weight, 4), round(cost, 4)

def calculate_processing_cost(shape, size, complexity=1):
    """
    计算加工成本
    """
    base_cost = 10
    if shape == "轴类":
        base_cost = 15
    return base_cost * size * complexity

def calculate_total_cost(volume, shape, size):
    """
    计算总成本
    """
    material = calculate_material_cost(volume)
    processing = calculate_processing_cost(shape, size)
    return material + processing