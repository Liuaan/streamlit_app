class CoordinateMapper:
    def __init__(self, pixel_per_mm):
        if pixel_per_mm <= 0:
            raise ValueError("pixel_per_mm 必须为正数")
        self.pixel_per_mm = pixel_per_mm

    def pixel_to_mm(self, pixel_val):
        return pixel_val / self.pixel_per_mm

    def convert_dimension(self, dim):
        return{
            "bbox_mm" : [
                self.pixel_to_mm(dim["bbox"][0]),
                self.pixel_to_mm(dim["bbox"][1]),
                self.pixel_to_mm(dim["bbox"][2]),
                self.pixel_to_mm(dim["bbox"][3])
            ],
            "value_mm" : dim["value"]
        }
         