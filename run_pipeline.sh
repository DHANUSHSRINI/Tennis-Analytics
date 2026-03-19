#!/bin/bash
set -e

INPUT_VIDEO="input_30s.mp4"

echo "=========================================="
echo "🎯 STEP 1: Player Tracking & Pose Estimation"
echo "=========================================="
# player_tracking_pose.py is already updated to use input_30s.mp4 internally
python3 player_tracking_pose.py
# Output: output_videos/player_tracking_pose_output.avi
# Data: output_videos/player_tracking_data.json

echo "=========================================="
echo "🎾 STEP 2: Ball Tracking (TrackNet)"
echo "=========================================="
cd TrackNet
python3 infer_on_video.py \
    --model_path "/Users/dhanushsrinivasan/Documents/player_tracking/model_best (1).pt" \
    --video_path "../$INPUT_VIDEO" \
    --video_out_path "../output_videos/player_and_ball.mp4" \
    --extrapolation
cd ..
# Data: output_videos/player_and_ball_ball_data.json

echo "=========================================="
echo "📏 STEP 3: Court Detection & Tracking"
echo "=========================================="
cd TennisCourtDetector
python3 infer_in_video.py \
    --model_path "/Users/dhanushsrinivasan/Documents/player_tracking/model_tennis_court_det (1).pt" \
    --input_path "../output_videos/player_and_ball.mp4" \
    --output_path "../output_videos/court_output.mp4" \
    --use_homography
cd ..

echo "=========================================="
echo "📊 STEP 4: Analytics Consolidation & Minimap Overlay"
echo "=========================================="
# analytics_processor.py takes the intermediate video and overlays the minimap
python3 analytics_processor.py

echo "=========================================="
echo "✅ All Steps Completed!"
echo "🎥 Final video: output_videos/final_combo.mp4"
echo "📈 Analytics: output_videos/final_analytics.json"
echo "=========================================="
