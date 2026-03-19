from utils import read_video, save_video
from trackers import PlayerTracker, PoseEstimator
from court_line_detector import CourtLineDetector
import cv2
import os
import json
import numpy as np

def main():
    # Path to the trimmed 30s input video
    input_video_path = "/Users/dhanushsrinivasan/Documents/player_tracking/input_30s.mp4"
    output_video_path = "output_videos/player_tracking_pose_output.avi"
    data_output_path = "output_videos/player_tracking_data.json"
    
    # Ensure output directory exists
    os.makedirs("output_videos", exist_ok=True)

    print(f"Reading video from {input_video_path}...")
    video_frames = read_video(input_video_path)
    
    if not video_frames:
        print("Error: Could not read video frames.")
        return

    # Detect and Track Players
    print("Initializing PlayerTracker...")
    player_tracker = PlayerTracker(model_path="models/yolo12n.pt")
    
    # Initialize PoseEstimator with a larger model for better accuracy
    # Using yolo11m-pose.pt (medium) for good balance of speed and accuracy
    print("Initializing PoseEstimator with yolo11m-pose.pt...")
    pose_estimator = PoseEstimator(model_path="models/yolo11m-pose.pt")
    
    print("Detecting and tracking players in frames...")
    # We set read_from_stub=False because this is a new video
    player_detections = player_tracker.detect_frames(video_frames, read_from_stub=False)

    # Detect Tennis Court Keypoints for filtering
    court_model_path = "models/keypoints_model_50.pth"
    court_keypoints = None
    if os.path.exists(court_model_path):
        print(f"Initializing CourtLineDetector with {court_model_path}...")
        court_line_detector = CourtLineDetector(court_model_path)
        print("Detecting court keypoints...")
        court_keypoints = court_line_detector.predict(video_frames[0])
        
        # Choose & Filter Players (to keep only the 2 main players)
        print("Filtering players based on court keypoints...")
        player_detections = player_tracker.choose_and_filter_players(court_keypoints, player_detections)
    else:
        print(f"Warning: Court model not found at {court_model_path}. Skipping player filtering.")

    # Get poses and store them in the detections
    print("Extracting pose keypoints...")
    # This also draws them, but we want the raw data for analytics
    for frame_idx, frame in enumerate(video_frames):
        if frame_idx < len(player_detections):
            frame_poses = pose_estimator.get_poses(frame, player_detections[frame_idx])
            # Store poses in detections for this frame
            for player_id, pose in frame_poses.items():
                if player_id in player_detections[frame_idx]:
                    player_detections[frame_idx][player_id]['pose'] = pose.tolist()

    # Save tracking and pose data to JSON
    print(f"Saving tracking data to {data_output_path}...")
    # Prepare data for JSON (convert int64/float32 to standard types)
    serializable_data = {}
    for frame_idx, detections in enumerate(player_detections):
        serializable_data[str(frame_idx)] = {}
        for track_id, info in detections.items():
            serializable_data[str(frame_idx)][str(track_id)] = {
                'bbox': [float(coord) for coord in info['bbox']],
                'pose': info.get('pose')
            }
            
    with open(data_output_path, 'w') as f:
        json.dump({
            'player_detections': serializable_data,
            'court_keypoints': court_keypoints.tolist() if court_keypoints is not None else None
        }, f)

    # Draw Output
    print("Drawing output visualizations...")
    output_video_frames = player_tracker.draw_bboxes(video_frames, player_detections)
    output_video_frames = pose_estimator.draw_keypoints(output_video_frames, player_detections)

    # Save Video
    print(f"Saving output video to {output_video_path}...")
    save_video(output_video_frames, output_video_path)
    print("Done!")

if __name__ == "__main__":
    main()
