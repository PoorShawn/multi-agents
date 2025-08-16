import tempfile
import cv2
import os

def extract_video_frames(video_file_path, num_frames):

    # os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_file_path)
    if not cap.isOpened():
        print(f"Error opening video file {video_file_path}")
        return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    duration = total_frames / fps if fps > 0 else 0

    if total_frames <= num_frames:
        frame_indices = list(range(total_frames))
    else:
        frame_indices = [int(i * total_frames / num_frames) for i in range(num_frames)]

    temp_dir = tempfile.mkdtemp()
    frame_paths = []

    for i, frame_idx in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:  
            frame_path = os.path.join(temp_dir, f"{i:03d}.jpg")
            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)
        else:
            print(f"Error reading frame {frame_idx} from {video_file_path}")

    cap.release()
    return frame_paths