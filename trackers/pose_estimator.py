import cv2
import numpy as np
from ultralytics import YOLO

class PoseEstimator:
    def __init__(self, model_path="yolo11n-pose.pt"):
        # Load a pre-trained YOLO pose model
        self.model = YOLO(model_path)
        self.connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),  # Face
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Arms
            (5, 11), (6, 12), (11, 12),  # Torso
            (11, 13), (13, 15), (12, 14), (14, 16) # Legs
        ]

    def _get_frame_poses(self, frame):
        results = self.model(frame, verbose=False)[0]
        frame_poses = []
        if results.keypoints is not None and len(results.keypoints) > 0:
            for i in range(len(results.keypoints)):
                pose_bbox = results.boxes.xyxy[i].cpu().numpy()
                kps = results.keypoints.xy[i].cpu().numpy()
                confs = results.keypoints.conf[i].cpu().numpy() if results.keypoints.conf is not None else np.ones(len(kps))
                frame_poses.append({"bbox": pose_bbox, "keypoints": kps, "confs": confs})
        return frame_poses

    def get_poses(self, frame, player_dict):
        """
        Returns a dictionary mapping track_id to keypoints for players in the frame.
        """
        frame_poses = self._get_frame_poses(frame)
        result_poses = {}

        for track_id, track_info in player_dict.items():
            tx1, ty1, tx2, ty2 = track_info['bbox']
            best_pose = None
            max_iou = 0.0
            
            for pose in frame_poses:
                px1, py1, px2, py2 = pose["bbox"]
                xA = max(tx1, px1)
                yA = max(ty1, py1)
                xB = min(tx2, px2)
                yB = min(ty2, py2)
                interArea = max(0, xB - xA) * max(0, yB - yA)
                if interArea > 0:
                    boxAArea = (tx2 - tx1) * (ty2 - ty1)
                    boxBArea = (px2 - px1) * (py2 - py1)
                    iou = interArea / float(boxAArea + boxBArea - interArea)
                    if iou > max_iou:
                        max_iou = iou
                        best_pose = pose
            
            if best_pose is not None and max_iou > 0.1:
                result_poses[track_id] = best_pose["keypoints"]
        
        return result_poses

    def draw_keypoints(self, video_frames, player_detections):
        output_video_frames = []
        keypoint_color = (0, 255, 0)
        skeleton_color = (255, 0, 0)

        for frame, player_dict in zip(video_frames, player_detections):
            frame_with_pose = frame.copy()
            # If poses are already in player_dict, use them, otherwise detect
            for track_id, track_info in player_dict.items():
                keypoints = track_info.get('pose')
                if keypoints is not None:
                    keypoints = np.array(keypoints)
                    drawn_kps = {}
                    for i, kp in enumerate(keypoints):
                        if kp[0] > 0 or kp[1] > 0:
                            full_x, full_y = int(kp[0]), int(kp[1])
                            drawn_kps[i] = (full_x, full_y)
                            cv2.circle(frame_with_pose, (full_x, full_y), 4, keypoint_color, -1)
                    
                    for (i, j) in self.connections:
                        if i in drawn_kps and j in drawn_kps:
                            pt1 = drawn_kps[i]; pt2 = drawn_kps[j]
                            cv2.line(frame_with_pose, pt1, pt2, skeleton_color, 2)
                else:
                    # Fallback to detection if pose not pre-extracted
                    poses = self.get_poses(frame, {track_id: track_info})
                    if track_id in poses:
                        keypoints = poses[track_id]
                        drawn_kps = {}
                        for i, kp in enumerate(keypoints):
                            if kp[0] > 0 or kp[1] > 0:
                                full_x, full_y = int(kp[0]), int(kp[1])
                                drawn_kps[i] = (full_x, full_y)
                                cv2.circle(frame_with_pose, (full_x, full_y), 4, keypoint_color, -1)
                        for (i, j) in self.connections:
                            if i in drawn_kps and j in drawn_kps:
                                pt1 = drawn_kps[i]; pt2 = drawn_kps[j]
                                cv2.line(frame_with_pose, pt1, pt2, skeleton_color, 2)
            
            output_video_frames.append(frame_with_pose)
        return output_video_frames
