from utils import read_video, save_video
from trackers import PlayerTracker
from court_line_detector import CourtLineDetector
import cv2
import os

def main():
    # Path to the input video provided by the user
    input_video_path = "/Users/dhanushsrinivasan/Documents/RogerAI/ball_tracking/input_10s.mp4"
    output_video_path = "output_videos/player_tracking_output.avi"
    
    # Ensure output directory exists
    os.makedirs("output_videos", exist_ok=True)

    print(f"Reading video from {input_video_path}...")
    video_frames = read_video(input_video_path)
    
    if not video_frames:
        print("Error: Could not read video frames.")
        return

    # Detect and Track Players
    print("Initializing PlayerTracker...")
    player_tracker = PlayerTracker(model_path="yolo12n.pt")
    
    print("Detecting and tracking players in frames...")
    # We set read_from_stub=False because this is a new video
    player_detections = player_tracker.detect_frames(video_frames, read_from_stub=False)

    # Detect Tennis Court Keypoints for filtering
    court_model_path = "models/keypoints_model_50.pth"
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

    # Draw Output
    print("Drawing bounding boxes on frames...")
    output_video_frames = player_tracker.draw_bboxes(video_frames, player_detections)

    # Save Video
    print(f"Saving output video to {output_video_path}...")
    save_video(output_video_frames, output_video_path)
    print("Done!")

if __name__ == "__main__":
    main()
