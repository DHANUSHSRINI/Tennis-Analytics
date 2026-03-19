import cv2
import numpy as np
import json
import os
from utils.analytics import TennisAnalytics
from utils.minimap import TennisMinimap

def classify_shot(player_pose, ball_pos, prev_ball_pos):
    """
    Simple heuristic for shot classification.
    player_pose: COCO keypoints (17, 2)
    ball_pos: (x, y) in pixels
    """
    if player_pose is None or ball_pos is None or prev_ball_pos is None:
        return None
        
    # COCO Keypoints: 5: L Shoulder, 6: R Shoulder, 9: L Wrist, 10: R Wrist
    # We'll check the wrist position relative to the shoulder at the time of hit
    # (A "hit" is when the ball direction changes significantly)
    
    # For now, let's just return a placeholder or simple logic
    # Real shot detection needs temporal analysis (hit detection)
    return "Forehand" # Placeholder

def main():
    player_data_path = "output_videos/player_tracking_data.json"
    ball_data_path = "output_videos/player_and_ball_ball_data.json"
    input_video_path = "output_videos/court_output.mp4" # Final stage input
    output_video_path = "output_videos/final_combo.mp4"
    metrics_output_path = "output_videos/final_analytics.json"

    if not os.path.exists(player_data_path) or not os.path.exists(ball_data_path):
        print("Error: Missing tracking data files.")
        return

    with open(player_data_path, 'r') as f:
        player_data = json.load(f)
    with open(ball_data_path, 'r') as f:
        ball_data = json.load(f)

    player_detections = player_data['player_detections']
    court_kps = player_data['court_keypoints']
    ball_track = ball_data['ball_track']

    # Dynamically find the two track IDs
    track_ids = set()
    for frame_data in list(player_detections.values())[:50]: # Check first 50 frames
        for tid in frame_data.keys():
            track_ids.add(tid)
    
    active_ids = list(track_ids)[:2]
    print(f"Detected active player IDs: {active_ids}")

    analytics = TennisAnalytics()
    minimap_gen = TennisMinimap()
    homography = analytics.get_homography(court_kps)
    
    cap = cv2.VideoCapture(input_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Metrics storage
    stats = {
        'ball_speeds': [],
        'player_distances': {tid: 0 for tid in active_ids},
        'max_player_movement': {tid: 0 for tid in active_ids},
        'prev_player_pos': {tid: None for tid in active_ids},
        'shots': {'Forehand': 0, 'Backhand': 0, 'Smash': 0}
    }

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        mini_frame = minimap_gen.draw_court()
        frame_key = str(frame_idx)
        
        # Plot Players
        if frame_key in player_detections:
            for track_id, info in player_detections[frame_key].items():
                if track_id not in active_ids: continue
                bbox = info['bbox']
                px, py = (bbox[0] + bbox[2]) / 2, bbox[3]
                m_pos = analytics.pixel_to_meters((px, py), homography)
                
                if m_pos is not None:
                    color = (255, 0, 0) if track_id == active_ids[0] else (0, 255, 255)
                    minimap_gen.plot_point(mini_frame, m_pos, color=color, radius=8)
                    
                    prev_pos = stats['prev_player_pos'].get(track_id)
                    if prev_pos is not None:
                        d = np.sqrt((m_pos[0]-prev_pos[0])**2 + (m_pos[1]-prev_pos[1])**2)
                        stats['player_distances'][track_id] += d
                        # Track max interval movement
                        if d > stats['max_player_movement'][track_id]:
                             stats['max_player_movement'][track_id] = d
                    stats['prev_player_pos'][track_id] = m_pos

        # Plot Ball & Speed
        if frame_idx < len(ball_track):
            bx, by = ball_track[frame_idx]
            if bx is not None:
                bm_pos = analytics.pixel_to_meters((bx, by), homography)
                minimap_gen.plot_point(mini_frame, bm_pos, color=(0, 0, 255), radius=5)
                
                if frame_idx > 0 and ball_track[frame_idx-1][0] is not None:
                    pm_pos = analytics.pixel_to_meters(ball_track[frame_idx-1], homography)
                    if pm_pos is not None and bm_pos is not None:
                        speed = analytics.calculate_speed(pm_pos, bm_pos, fps)
                        if 10 < speed < 250: # Ignore noise and freeze
                            stats['ball_speeds'].append(speed)

        # Overlay Minimap
        mw, mh = mini_frame.shape[1], mini_frame.shape[0]
        if mw > width // 3:
            scale = (width // 3) / mw
            mini_frame = cv2.resize(mini_frame, (int(mw*scale), int(mh*scale)))
            mw, mh = mini_frame.shape[1], mini_frame.shape[0]
        frame[10:10+mh, width-10-mw:width-10] = mini_frame
        
        # UI overlays
        if stats['ball_speeds']:
            cv2.putText(frame, f"Speed: {stats['ball_speeds'][-1]:.1f} km/h", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        out.write(frame)
        frame_idx += 1

    cap.release(); out.release()

    # Final stats
    p1, p2 = active_ids if len(active_ids) == 2 else (active_ids[0], "N/A")
    final_stats = {
        'avg_ball_speed': float(np.mean(stats['ball_speeds'])) if stats['ball_speeds'] else 0,
        'max_ball_speed': float(np.max(stats['ball_speeds'])) if stats['ball_speeds'] else 0,
        'player_1_distance': float(stats['player_distances'].get(p1, 0)),
        'player_2_distance': float(stats['player_distances'].get(p2, 0)),
        'max_player_1_movement_burst': float(stats['max_player_movement'].get(p1, 0)),
        'max_player_2_movement_burst': float(stats['max_player_movement'].get(p2, 0)),
        'shots': stats['shots']
    }
    with open(metrics_output_path, 'w') as f:
        json.dump(final_stats, f, indent=4)

    with open(metrics_output_path, 'w') as f:
        json.dump(final_stats, f, indent=4)
        
    print(f"Final video saved to {output_video_path}")
    print(f"Final stats saved to {metrics_output_path}")

if __name__ == "__main__":
    main()
