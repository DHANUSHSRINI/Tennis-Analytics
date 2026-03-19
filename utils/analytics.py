import numpy as np
import cv2

class TennisAnalytics:
    def __init__(self):
        # Standard tennis court dimensions in meters
        self.SINGLES_WIDTH = 8.23
        self.DOUBLES_WIDTH = 10.97
        self.COURT_LENGTH = 23.77
        self.SERVICE_LINE_TO_NET = 6.40
        self.NET_TO_BASELINE = 11.885
        
        # Real world coordinates of the 14 keypoints used by TennisCourtDetector
        # Center of the net is (0,0). 
        # x-axis: width, y-axis: length (top of image is negative Y)
        
        # 0,1: baseline_top (left, right)
        # 2,3: baseline_bottom (left, right)
        # 4,5: left_inner_line (top, bottom)
        # 6,7: right_inner_line (top, bottom)
        # 8,9: top_inner_line (left, right)
        # 10,11: bottom_inner_line (left, right)
        # 12,13: middle_line (top, bottom)
        
        sw = self.SINGLES_WIDTH / 2
        dw = self.DOUBLES_WIDTH / 2
        hl = self.COURT_LENGTH / 2
        sl = self.SERVICE_LINE_TO_NET
        
        self.real_world_kps = np.array([
            [-dw, -hl], [dw, -hl],      # baseline_top
            [-dw, hl], [dw, hl],        # baseline_bottom
            [-sw, -hl], [-sw, hl],      # left_inner_line
            [sw, -hl], [sw, hl],        # right_inner_line
            [-sw, -sl], [sw, -sl],      # top_inner_line
            [-sw, sl], [sw, sl],        # bottom_inner_line
            [0, -sl], [0, sl]           # middle_line
        ], dtype=np.float32)

    def get_homography(self, image_kps):
        """
        Calculates homography from image keypoints to real world meters.
        image_kps: list of (x,y) tuples or flattened array
        """
        if isinstance(image_kps, (list, np.ndarray)) and len(image_kps) == 28:
            image_kps = np.array(image_kps).reshape(-1, 2)
            
        # Filter out invalid keypoints (0,0) or None
        valid_idx = []
        for i, (x, y) in enumerate(image_kps):
            if x != 0 and y != 0 and x is not None and y is not None:
                valid_idx.append(i)
                
        if len(valid_idx) < 4:
            return None
            
        src_pts = np.float32(image_kps[valid_idx])
        dst_pts = np.float32(self.real_world_kps[valid_idx])
        
        matrix, _ = cv2.findHomography(src_pts, dst_pts)
        return matrix

    def pixel_to_meters(self, point, matrix):
        if matrix is None:
            return None
        px, py = point
        pts = np.array([[[px, py]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(pts, matrix)
        return dst[0][0]

    def calculate_speed(self, p1, p2, fps):
        if p1 is None or p2 is None:
            return 0
        dist = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
        speed_mps = dist * fps
        speed_kmh = speed_mps * 3.6
        return speed_kmh
