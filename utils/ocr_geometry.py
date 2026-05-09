"""
基于 Donut OCR 解析后的尺寸数值（毫米）估算净面积与体积。
与像素尺度/YOLO 轮廓无关；数值来自 dimension_parser.extract_number。
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple


def _vals(parsed_dims: List[dict], class_name: str) -> List[float]:
    out = []
    for d in parsed_dims:
        if d.get("class_name") != class_name:
            continue
        v = float(d.get("value") or 0)
        if v > 0:
            out.append(v)
    return out


def estimate_area_volume_mm(
    parsed_dims: Optional[List[dict]],
    part_class_code: Optional[str],
    thickness_mm: float = 10.0,
    margin_diam: float = 0.0,  
    margin_len: float = 0.0,     
    margin_wid: float = 0.0,     
    margin_hgt: float = 0.0,     
) -> Tuple[float, float, float, str]:
    """
    返回 (面积 mm², 体积 mm³, 放料余量体积 mm³, 说明文案)。
    厚度 thickness_mm 用于板类/盘类拉伸及缺轴向长度时的占位体积。
    """
    if not parsed_dims:
        return 0.0, 0.0, 0.0, "未识别到尺寸 OCR"

    diameters = _vals(parsed_dims, "diameter_dim")
    linears = _vals(parsed_dims, "linear_dim")
    # hole_diams = _vals(parsed_dims, "inner_hole")

    code = part_class_code or "irregular_class"

    def circle_area(d: float) -> float:
        r = d / 2.0
        area = math.pi * r * r
        return max(area, 0.0)

    def cylinder_vol_outer_only(D: float, L: float) -> float:
        r = D / 2.0
        v = math.pi * r * r * L
        return max(v, 0.0)

    # ---------- 轴类 / 套类 / 齿轮 / 盘类：圆柱 V = π(D/2)² L，截面面积扣孔 ----------
    if code in ("shaft_class", "sleeve_class", "gear_class", "disk_class"):
        if diameters and linears:
            D = max(diameters)
            L = max(linears)
            r = D / 2.0
            area = circle_area(D)
            vol = cylinder_vol_outer_only(D, L)
            margin_vol = cylinder_vol_outer_only(D + margin_diam, L + margin_len)

            return (
                round(area, 4),
                round(vol, 4),
                round(margin_vol, 4),
                f"圆柱近似：外径 max(OCR 直径)={D:.3g} mm，长 max(OCR 线性)={L:.3g} mm；孔径未扣减",
            )
        #暂不考虑，不添加额外放料
        if diameters:
            D = max(diameters)
            r = D / 2.0
            area = circle_area(D)
            vol = area * thickness_mm
            margin_vol = cylinder_vol_outer_only(D + margin_diam, thickness_mm + margin_len)
            return (
                round(area, 4),
                round(vol, 4),
                round(margin_vol, 4),
                f"仅有直径：外径={D:.3g} mm，轴向长度缺省用板厚 {thickness_mm:.3g} mm 估体积",
            )

    # ---------- 箱体 / 异形 / 缺省：优先两向线性成矩形，否则单圆直径 ----------
    if len(linears) >= 2:
        ls = sorted(linears, reverse=True)
        L, W = ls[0], ls[1]
        margin_L = ls[0] + margin_len
        margin_W = ls[1] + margin_wid
        margin_thickness_mm = thickness_mm + margin_hgt

        area = max(L * W , 0.0)
        vol = area * thickness_mm

        margin_area = max(margin_L * margin_W , 0.0)
        margin_vol = margin_area * margin_thickness_mm
        return (
            round(area, 4),
            round(vol, 4),
            round(margin_vol, 4),
            f"矩形近似：{L:.3g}×{W:.3g} mm，厚 {thickness_mm:.3g} mm",
        )

    if diameters:
        D = max(diameters)
        area = circle_area(D)
        vol = area * thickness_mm
        margin_vol = circle_area(D + margin_diam) * (thickness_mm + margin_len)
        return (
            round(area, 4),
            round(vol, 4),
            round(margin_vol, 4),
            f"圆近似：直径={D:.3g} mm，厚 {thickness_mm:.3g} mm",
        )

    if len(linears) == 1:
        return (
            0.0,
            0.0,
            0.0,
            "仅有单项线性尺寸，无法唯一确定面积（需至少两项线性或一项直径）",
        )

    return 0.0, 0.0, 0.0, "OCR 无数值或未匹配几何规则"
