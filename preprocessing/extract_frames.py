import cv2
import os
from pathlib import Path
# project root = parent of the preprocessing folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "ucf_subset"
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "frames"

FRAME_STRIDE = 5          # take every 5th frame
TARGET_SIZE = (224, 224)  # width, height


def extract_frames_from_video(video_path, out_dir):
    cap = cv2.VideoCapture(str(video_path))
    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % FRAME_STRIDE == 0:
            frame = cv2.resize(frame, TARGET_SIZE)
            out_path = out_dir / f"frame_{saved_idx:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()


def main():
    for class_dir in RAW_DIR.iterdir():
        if not class_dir.is_dir():
            continue

        print(f"[INFO] Processing class: {class_dir.name}")

        for video_file in class_dir.iterdir():
            if video_file.suffix.lower() not in [".avi", ".mp4"]:
                continue

            video_out_dir = OUT_DIR / class_dir.name / video_file.stem
            video_out_dir.mkdir(parents=True, exist_ok=True)

            extract_frames_from_video(video_file, video_out_dir)


if __name__ == "__main__":
    main()


