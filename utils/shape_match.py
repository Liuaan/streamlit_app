import cv2
import numpy as np

class MechanicalPartClassifier:
    """
    机械零件六大类分类（单零件、多视图）
    轴类 / 套类 / 盘类 / 齿轮类 / 箱体座类 / 异形类
    """
    def __init__(self, outer_contour, all_contours):
        self.all_cnts = all_contours
        self.valid_contours = self._get_valid_parts()
        
        self.total_features = self._extract_all_view_features()

    def _get_valid_parts(self):
        valid = []
        for cnt in self.all_cnts:
            area = cv2.contourArea(cnt)
            if area > 200:  
                valid.append(cnt)
        return valid

    def _extract_all_view_features(self):

        features = {
            "max_ratio": 0,       # 最大长宽比（判断轴类）
            "has_round_view": False,  # 是否有圆形/环形视图
            "has_tooth": False,   # 是否有齿轮齿形
            "max_holes": 0,       # 最大孔洞数
            "avg_circularity": 0, # 平均圆度
            "total_holes": 0      # 总孔洞数
        }

        circularities = []
        total_holes = 0

        for cnt in self.valid_contours:
            x, y, w, h = cv2.boundingRect(cnt)
            ratio = max(w, h) / (min(w, h) + 1e-6)
            area = cv2.contourArea(cnt)
            peri = cv2.arcLength(cnt, True)
            circularity = 4 * np.pi * area / (peri ** 2 + 1e-6)
            holes = self._count_holes_in_contour(cnt)

            features["max_ratio"] = max(features["max_ratio"], ratio)
            features["has_round_view"] |= (circularity > 0.6)
            features["has_tooth"] |= self._is_gear_contour(cnt)
            features["max_holes"] = max(features["max_holes"], holes)
            circularities.append(circularity)
            total_holes += holes

        features["total_holes"] = total_holes
        if circularities:
            features["avg_circularity"] = np.mean(circularities)

        return features    

    def _count_holes_in_contour(self, outer):
        """统计单个视图的内孔数"""
        holes = 0
        x_o, y_o, w_o, h_o = cv2.boundingRect(outer)
        for cnt in self.all_cnts:
            if cnt is outer: continue
            a = cv2.contourArea(cnt)
            if 50 < a < cv2.contourArea(outer)*0.8:
                x_c, y_c, w_c, h_c = cv2.boundingRect(cnt)
                cx, cy = x_c+w_c/2, y_c+h_c/2
                if x_o <= cx <= x_o+w_o and y_o <= cy <= y_o+h_o:
                    holes +=1
        return holes

    def _is_gear_contour(self, cnt):
        """判断单个轮廓是否是齿轮齿形"""
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02*peri, True)
        corners = len(approx)
        return 14 < corners < 80

    # ==================== 【综合判断规则】 ====================
    def is_shaft(self):
        """轴类：必须有细长视图 + 圆形/环形视图"""
        f = self.total_features
        return f["max_ratio"] > 3.5 and f["has_round_view"]

    def is_sleeve(self):
        """套类：有环形 + 带孔细长/矩形"""
        f = self.total_features
        return f["max_holes"] >=1 and f["has_round_view"] and f["max_ratio"]>2

    def is_disk(self):
        """盘类：圆形为主，扁平"""
        f = self.total_features
        return f["has_round_view"] and f["max_ratio"] < 2.2

    def is_gear(self):
        """齿轮类：有齿形"""
        return self.total_features["has_tooth"]

    def is_box_frame(self):
        """箱体类：多孔、多腔体、无明显圆形"""
        f = self.total_features
        return f["total_holes"] >=3 and not f["has_round_view"]

    def classify(self):
        """最终输出：整张图纸唯一类别"""
        if self.is_gear():
            return "gear_class", "齿轮类"
        elif self.is_sleeve():
            return "sleeve_class", "套类"
        elif self.is_disk():
            return "disk_class", "盘类"
        elif self.is_shaft():
            return "shaft_class", "轴类"
        elif self.is_box_frame():
            return "box_class", "座/箱体类"
        else:
            return "irregular_class", "异形类"

# ==================== 【使用方法】 ====================
def classify_single_part_from_drawing(contours):
    if not contours:
        return {
            "part_class_code": "00",
            "part_class_name": "unknown",
            "views_count": 0,
            "features": {}
        }
    
    outer_contour = max(contours, key=cv2.contourArea)

    classifier = MechanicalPartClassifier(outer_contour, contours)
    code, name = classifier.classify()
    
    return {
        "part_class_code": code,
        "part_class_name": name,
        "views_count": len(classifier.valid_contours),
        "features": classifier.total_features
    }