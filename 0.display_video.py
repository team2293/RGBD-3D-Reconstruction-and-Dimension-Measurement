import cv2
import os

# 1. Setup paths
dataset_path = r'rgbd_dataset_freiburg1_xyz'
rgb_folder = os.path.join(dataset_path, 'rgb')
output_video = os.path.join(dataset_path, 'rgb_sequence.mp4')

# 2. Get and sort images
images = [f for f in os.listdir(rgb_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
images.sort()

if len(images) == 0:
    print("No images found.")
    exit()

print(f"Found {len(images)} images.")
print(f"Output video will be saved to:\n{output_video}")

# 3. Read first frame to get size
first_frame = cv2.imread(os.path.join(rgb_folder, images[0]))
height, width, _ = first_frame.shape

# 4. Choose FPS (adjust if you want)
fps = 30   # play nicely like a smooth camera stream

# 5. Create the video writer (mp4, H.264 or MP4V fallback)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# 6. Write all frames
for img_name in images:
    path = os.path.join(rgb_folder, img_name)
    frame = cv2.imread(path)
    
    if frame is None:
        print(f"Warning: Could not read {img_name}")
        continue
    
    video_writer.write(frame)

# 7. Finish
video_writer.release()
print("Video export complete! 🎉")
