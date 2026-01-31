from pathlib import Path
from src.datasets.video_dataset import VideoClipDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ds = VideoClipDataset(
    index_csv=str(PROJECT_ROOT / "data" / "index.csv"),
    split_videos_txt=str(PROJECT_ROOT / "data" / "splits" / "train_videos.txt"),
    clip_len=16,
    transform=None,
    limit=5,
)

for i in range(len(ds)):
    clip, label = ds[i]
    print(i, clip.shape, label, clip.min().item(), clip.max().item())
