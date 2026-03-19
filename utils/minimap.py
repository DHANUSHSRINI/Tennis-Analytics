import cv2
import numpy as np

class TennisMinimap:
    def __init__(self):
        # Standard tennis court dimensions in meters
        self.SINGLES_WIDTH = 8.23
        self.DOUBLES_WIDTH = 10.97
        self.COURT_LENGTH = 23.77
        self.SERVICE_LINE_TO_NET = 6.40
        self.NET_TO_BASELINE = 11.885
        
        # Minimap configuration
        self.scale = 20  # 1 meter = 20 pixels
        self.padding = 50
        self.width = int(self.DOUBLES_WIDTH * self.scale + self.padding * 2)
        self.height = int(self.COURT_LENGTH * self.scale + self.padding * 2)
        
        # Mapping constants
        self.center_x = self.width // 2
        self.center_y = self.height // 2
        
    def draw_court(self):
        # Create blank image
        minimap = np.full((self.height, self.width, 3), (255, 255, 255), dtype=np.uint8)
        
        # Scale to pixels
        dw = int(self.DOUBLES_WIDTH * self.scale / 2)
        sw = int(self.SINGLES_WIDTH / 2 * self.scale)
        hl = int(self.COURT_LENGTH / 2 * self.scale)
        sl = int(self.SERVICE_LINE_TO_NET * self.scale)
        cx, cy = self.center_x, self.center_y
        
        # Court background (green)
        cv2.rectangle(minimap, (cx-dw-20, cy-hl-20), (cx+dw+20, cy+hl+20), (100, 180, 50), -1)
        
        # Boundaries
        cv2.rectangle(minimap, (cx-dw, cy-hl), (cx+dw, cy+hl), (255, 255, 255), 2)
        
        # Service boxes
        cv2.line(minimap, (cx-sw, cy-sl), (cx+sw, cy-sl), (255, 255, 255), 2)
        cv2.line(minimap, (cx-sw, cy+sl), (cx+sw, cy+sl), (255, 255, 255), 2)
        
        # Middle lines
        cv2.line(minimap, (cx, cy-sl), (cx, cy+sl), (255, 255, 255), 2)
        cv2.line(minimap, (cx-dw, cy), (cx+dw, cy), (255, 255, 255), 2) # Net line
        
        # Inner singles lines
        cv2.line(minimap, (cx-sw, cy-hl), (cx-sw, cy+hl), (255, 255, 255), 2)
        cv2.line(minimap, (cx+sw, cy-hl), (cx+sw, cy+hl), (255, 255, 255), 2)
        
        return minimap

    def plot_point(self, minimap, point_meters, color=(0, 0, 255), radius=5):
        if point_meters is None:
            return minimap
        
        x_m, y_m = point_meters
        px = int(self.center_x + x_m * self.scale)
        py = int(self.center_y + y_m * self.scale)
        
        cv2.circle(minimap, (px, py), radius, color, -1)
        return minimap
