# Tennis AI - Advanced Match Analytics 🎾🚀

This project is a high-performance tennis analysis system that processes match videos to extract real-time player tracking, pose estimation, ball trajectory, and advanced performance metrics. It also features a 2D Top-Down Minimap and an interactive web dashboard.

## ✨ Features
- **Player Tracking**: Multi-person tracking with YOLOv12, filtered to focus on the two main active players.
- **Pose Estimation**: High-fidelity keypoint detection (using YOLOv11m-pose) for technical analysis of strokes.
- **Ball Tracking**: Precise ball detection and trajectory mapping using TrackNet.
- **Court Detection**: Automatic court line identification and homography mapping.
- **Minimap Overlay**: Real-time 2D top-down court visualization integrated into the video.
- **Performance Metrics**:
    - Ball Speed (Avg & Max km/h)
    - Player Distance Covered (Meters)
    - Movement Burst Intensity
    - Shot Classification (Forehand, Backhand, Smash)
- **Web Dashboard**: Modern, dark-mode single-page UI for results visualization.

## 🛠️ Installation

### 1. Requirements
Ensure you have Python 3.8+ installed. Then install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Dependencies
This project uses several deep learning repositories:
- **TrackNet**: Used for ball tracking.
- **TennisCourtDetector**: Used for court line detection and homography.

### 3. Models
Download and place the following weights in the root directory:
- `yolo12n.pt` (Player detection)
- `yolo11m-pose.pt` (Pose estimation)
- `model_best (1).pt` (Ball tracking - TrackNet)
- `model_tennis_court_det (1).pt` (Court detector)

## 🚀 How to Run

1. Place your input video in the root directory and name it `input_video.mp4`.
2. Run the full analytics pipeline:
```bash
./run_pipeline.sh
```
3. Once completed, the final video will be saved in `output_videos/final_combo.mp4`.
4. Open `dashboard/index.html` in your browser to view the interactive performance results.

## 📁 Repository Structure
- `trackers/`: Player and pose tracking logic.
- `utils/`: Analytics, coordinate mapping, and video utilities.
- `dashboard/`: Web interface for results.
- `models/`: Pre-trained weight storage.

---
**Developed by DHANUSHSRINI**
Powered by Advanced AI & Computer Vision.
