#Import All the Required Libraries
import cv2
import pickle
from ultralytics import YOLO
from utils import measure_distance, get_center_bbox
class PlayerTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
    def choose_and_filter_players(self, court_keypoints, player_detections):
        player_detections_first_frame = player_detections[0]
        chosen_player = self.choose_players(court_keypoints, player_detections_first_frame)
        filtered_player_detections = []
        for player_det in player_detections:
            filtered_player_dict = {track_id : info for track_id, info in player_det.items() if track_id in chosen_player}
            filtered_player_detections.append(filtered_player_dict)
        return filtered_player_detections

    def choose_players(self, court_keypoints, player_dict):
        # Determine court vertical center
        y_keypoints = []
        for i in range(1, len(court_keypoints), 2):
            y_keypoints.append(court_keypoints[i])
        court_center_y = sum(y_keypoints) / len(y_keypoints) if len(y_keypoints) > 0 else 0

        # Divide players into top (far) and bottom (near) halves
        top_players = {}
        bottom_players = {}
        for track_id, info in player_dict.items():
            bbox = info['bbox']
            player_center = get_center_bbox(bbox)
            if player_center[1] < court_center_y:
                top_players[track_id] = info
            else:
                bottom_players[track_id] = info

        # Function to find the player closest to the net (court_center_y)
        def find_best_player(player_group):
            min_dist_y = float('inf')
            best_id = None
            for tid, info in player_group.items():
                bbox = info['bbox']
                p_center = get_center_bbox(bbox)
                # Distance to the net (vertical center of the court)
                dist_y = abs(p_center[1] - court_center_y)
                if dist_y < min_dist_y:
                    min_dist_y = dist_y
                    best_id = tid
            return best_id

        chosen_players = []
        best_top = find_best_player(top_players)
        if best_top is not None:
             chosen_players.append(best_top)
             
        best_bot = find_best_player(bottom_players)
        if best_bot is not None:
             chosen_players.append(best_bot)
        
        # Fallback if we didn't get 2 players
        if len(chosen_players) < 2:
             print("Warning: Could not find 2 players using half-court logic. Falling back to simple distance.")
             distances = []
             for track_id, info in player_dict.items():
                 bbox = info['bbox']
                 player_center = get_center_bbox(bbox)
                 min_distance = float('inf')
                 for i in range(0, len(court_keypoints), 2):
                     court_keypoint = (court_keypoints[i], court_keypoints[i + 1])
                     distance = measure_distance(player_center, court_keypoint)
                     if distance < min_distance:
                         min_distance = distance
                 distances.append((track_id, min_distance))
             distances.sort(key = lambda x: x[1])
             chosen_players = [distances[0][0], distances[1][0]] if len(distances) >= 2 else [d[0] for d in distances]

        return chosen_players

    def detect_frame(self, frame):
        results = self.model.track(frame, persist=True)[0]
        class_names = results.names
        player_dict = {}
        for box in results.boxes:
            track_id = int(box.id.tolist()[0])
            result = box.xyxy.tolist()[0]
            class_ids = box.cls.tolist()[0]
            det_class_names = class_names[class_ids]
            if det_class_names == "person":
                player_dict[track_id] = {"bbox": result}
        return player_dict
    def detect_frames(self, frames, read_from_stub=False, stub_path=None):
        player_detections = []
        if read_from_stub and stub_path is not None:
            with open(stub_path, 'rb') as f:
                player_detections = pickle.load(f)
                return player_detections
        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detections.append(player_dict)
        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(player_detections, f)
        return player_detections
    def draw_bboxes(self, video_frames, player_detections):
        output_video_frames = []
        for frame, player_dict in zip(video_frames, player_detections):
            for track_id, info in player_dict.items():
                x1, y1, x2, y2 = info['bbox']
                cv2.putText(frame, f"Player ID: {track_id}", (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,0,255), 2)
            output_video_frames.append(frame)
        return output_video_frames
