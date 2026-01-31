import csv
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INDEX_CSV = PROJECT_ROOT / "data" / "index.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

def main():
    random.seed(SEED)

    # Collect unique videos
    videos = set()
    with open(INDEX_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            videos.add(row["video_dir"])

    videos = sorted(list(videos))
    random.shuffle(videos)

    n = len(videos)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_videos = videos[:n_train]
    val_videos = videos[n_train:n_train + n_val]
    test_videos = videos[n_train + n_val:]

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    (SPLITS_DIR / "train_videos.txt").write_text("\n".join(train_videos), encoding="utf-8")
    (SPLITS_DIR / "val_videos.txt").write_text("\n".join(val_videos), encoding="utf-8")
    (SPLITS_DIR / "test_videos.txt").write_text("\n".join(test_videos), encoding="utf-8")

    print(f"[DONE] Total videos: {n}")
    print(f"[DONE] Train: {len(train_videos)} | Val: {len(val_videos)} | Test: {len(test_videos)}")
    print(f"[OUT] {SPLITS_DIR}")

if __name__ == "__main__":
    main()
