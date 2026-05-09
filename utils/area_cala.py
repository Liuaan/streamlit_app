import math

class AreaCalculator:
    def __init__(self):
        pass

    # OBB 8个坐标点 转多边形点列表
    def obb_to_points(self, obb_box):
        """
        :param obb_box: yolo obb box [x1,y1,x2,y2,x3,y3,x4,y4]
        :return: [(x1,y1), (x2,y2)...]
        """
        points = []
        for i in range(0, 8, 2):
            points.append((obb_box[i], obb_box[i+1]))
        return points

    # 鞋带公式 计算单多边形面积
    def polygon_area(self, points):
        area = 0.0
        n = len(points)
        for i in range(n):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % n]
            area += (x1 * y2) - (x2 * y1)
        return abs(area) / 2.0

    # 单个YOLO轮廓目标 直接算面积
    def get_contour_area(self, det):
        points = self.obb_to_points(det["box"])
        return self.polygon_area(points)

    # 批量：计算外轮廓 - 所有内孔 = 零件净面积
    def calc_net_area(self, outer_contour, inner_hole_list):
        """
        :param outer_contour: 外轮廓yolo det
        :param inner_hole_list: 内孔det列表
        :return: 净面积
        """
        outer_area = self.get_contour_area(outer_contour)
        total_hole = 0.0
        for hole in inner_hole_list:
            total_hole += self.get_contour_area(hole)
        net = outer_area - total_hole
        return max(net, 0.0)

    def polygon_centroid(self, points):
        """简单多边形面积形中心 (cx, cy) 与绝对面积；顶点须按边界顺序排列。"""
        n = len(points)
        if n < 3:
            if n == 0:
                return 0.0, 0.0, 0.0
            sx = sum(p[0] for p in points) / n
            sy = sum(p[1] for p in points) / n
            return sx, sy, 0.0
        signed_twice = 0.0
        cx_num = 0.0
        cy_num = 0.0
        for i in range(n):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % n]
            cross = x1 * y2 - x2 * y1
            signed_twice += cross
            cx_num += (x1 + x2) * cross
            cy_num += (y1 + y2) * cross
        if abs(signed_twice) < 1e-12:
            sx = sum(p[0] for p in points) / n
            sy = sum(p[1] for p in points) / n
            return sx, sy, 0.0
        area = abs(signed_twice) / 2.0
        cx = cx_num / (3.0 * signed_twice)
        cy = cy_num / (3.0 * signed_twice)
        return cx, cy, area

    def calc_net_centroid(self, outer_contour, inner_hole_list):
        """
        净截面形中心（外轮廓减孔洞的一阶矩加权），用于回转体帕普斯定理。
        假设孔洞互不重叠且位于外轮廓内。
        """
        if not outer_contour:
            return 0.0, 0.0
        ox_pts = self.obb_to_points(outer_contour["box"])
        cx_o, cy_o, a_o = self.polygon_centroid(ox_pts)
        if a_o < 1e-12:
            return cx_o, cy_o
        mx = a_o * cx_o
        my = a_o * cy_o
        a_net = a_o
        for hole in inner_hole_list or []:
            hx, hy, a_h = self.polygon_centroid(self.obb_to_points(hole["box"]))
            mx -= a_h * hx
            my -= a_h * hy
            a_net -= a_h
        if a_net <= 1e-12:
            return cx_o, cy_o
        return mx / a_net, my / a_net