import cv2

input_video = '/Users/dhanushsrinivasan/Documents/RogerAI/ball_tracking/input_video.mp4'
output_video = '/Users/dhanushsrinivasan/Documents/player_tracking/input_30s.mp4'

cap = cv2.VideoCapture(input_video)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

frame_count = 0
max_frames = int(fps * 30)

print(f"Trimming {max_frames} frames ({fps} fps)...")

while cap.isOpened() and frame_count < max_frames:
    ret, frame = cap.read()
    if not ret:
        break
    out.write(frame)
    frame_count += 1
    if frame_count % 100 == 0:
        print(f"Processed {frame_count} frames...")

cap.release()
out.release()
print(f"Done! Saved to {output_video}")
