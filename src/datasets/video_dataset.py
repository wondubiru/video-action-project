import csv
from pathlib import Path
from typing import Optional, List, Dict

import torch
from torch.utils.data import Dataset
from PIL import Image


class VideoClipDataset(Dataset):
    """
    Loads fixed-length clips from pre-extracted frame folders using index.csv.

    Returns:
        clip: Tensor (T, C, H, W) float32 in [0,1] (or normalized if you add transforms)
        label: int
    """

    def __init__(
        self,
        index_csv: str,
        split_videos_txt: str,
        clip_len: int = 16,
        transform=None,
        limit: Optional[int] = None,
    ):
        self.index_csv = Path(index_csv)
        self.split_videos_txt = Path(split_videos_txt)
        self.clip_len = clip_len
        self.transform = transform

        # Load allowed video_dirs for this split
        allowed_videos = set(
            v.strip()
            for v in self.split_videos_txt.read_text(encoding="utf-8").splitlines()
            if v.strip()
        )

        # Load rows from index.csv filtered by split
        rows: List[Dict] = []
        with open(self.index_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Keep only clips whose video_dir is in this split
                if row["video_dir"] in allowed_videos:
                    rows.append(row)

        if limit is not None:
            rows = rows[:limit]

        self.rows = rows

        if len(self.rows) == 0:
            raise ValueError(
                f"No clips found. Check paths:\n"
                f"index_csv={self.index_csv}\n"
                f"split_videos_txt={self.split_videos_txt}\n"
                f"Allowed videos loaded: {len(allowed_videos)}"
            )

        # Optional: store class info
        self.class_names = sorted({r["class_name"] for r in self.rows})

        print(
            f"[VideoClipDataset] Loaded {len(self.rows)} clips from split "
            f"({self.split_videos_txt.name})"
        )

    def __len__(self):
        return len(self.rows)

    def _load_frame(self, frame_path: Path) -> torch.Tensor:
        # Load with PIL to keep dependencies light (OpenCV also fine)
        img = Image.open(frame_path).convert("RGB")  # (H, W, 3)

        if self.transform is not None:
            img = self.transform(img)  # expected (C, H, W) tensor
            return img

        # Default: convert to tensor manually (C, H, W) in [0,1]
        img_t = torch.from_numpy(
            (torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
             .view(img.size[1], img.size[0], 3)
             .numpy())
        )  # (H, W, 3) uint8

        img_t = img_t.permute(2, 0, 1).contiguous().float() / 255.0  # (C, H, W)
        return img_t

    def __getitem__(self, idx: int):
        row = self.rows[idx]

        video_dir = Path(row["video_dir"])
        start = int(row["start"])
        end = int(row["end"])
        label = int(row["class_id"])

        # Sanity: ensure clip length
        if end - start != self.clip_len:
            # If mismatch, we still try to load based on start/end
            pass

        frames = []
        for i in range(start, end):
            frame_path = video_dir / f"frame_{i:05d}.jpg"
            if not frame_path.exists():
                raise FileNotFoundError(f"Missing frame: {frame_path}")
            frames.append(self._load_frame(frame_path))

        # Stack -> (T, C, H, W)
        clip = torch.stack(frames, dim=0)

        return clip, label
