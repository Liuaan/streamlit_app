class ViewManager:
    def __init__(self):
        self.views = []  # 存储所有视图：主视图 + 剖视图 + 小视图

    # ==========================
    # 添加一个视图（主图/剖视/详图）
    # ==========================
    def add_view(
        self, view_id, view_type, outer=None, 
        inners=None, dims=None, parent_id=None):
        view = {
            "view_id": view_id,          # 唯一标识：main, A-A, B-B, detail1
            "view_type": view_type,      # front_view, section_view, detail_view
            "parent_id": parent_id,      # 归属主图ID
            "link_main_xy": None,        # 绑定到主图的坐标
            "link_main_segment": None,   # 绑定到主图的第几段轴
            "outer_contour": outer,      # 外轮廓
            "inner_holes": inners or [], # 内孔/键槽
            "dimensions": dims or [],    # 尺寸列表
        }
        self.views.append(view)

    # ==========================
    # 获取 主视图（唯一计算体积）
    # ==========================
    def get_main_view(self):
        for v in self.views:
            if v["view_type"] == "front_view":
                return v
        return None

    # ==========================
    # 获取所有关联的剖视图
    # ==========================
    def get_section_views(self, parent_view_id="main"):
        sections = []
        for v in self.views:
            if v["view_type"] == "section_view" and v["parent_id"] == parent_view_id:
                sections.append(v)
        return sections

    def get_top_views(self, parent_view_id="main"):
        for v in self.views:
            if v["view_type"] == "top_view":
                return v
        return None

    def get_left_views(self, parent_view_id="main"):
        for v in self.views:
            if v["view_type"] == "left_view":
                return v
        return None

    # ==========================
    # 清空所有视图
    # ==========================
    def clear(self):
        self.views = []