import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FRAMES_DIR = PROJECT_ROOT / "data" / "processed" / "frames"
OUT_CSV = PROJECT_ROOT / "data" / "index.csv"

CLIP_LEN = 16
STRIDE = 8

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def count_frames(video_dir: Path) -> int:
    return len([p for p in video_dir.iterdir() if p.suffix.lower() in IMG_EXTS])


def main():
    rows = []
    classes = sorted([d.name for d in FRAMES_DIR.iterdir() if d.is_dir()])
    class_to_id = {c: i for i, c in enumerate(classes)}

    for class_name in classes:
        class_dir = FRAMES_DIR / class_name

        for video_dir in sorted([d for d in class_dir.iterdir() if d.is_dir()]):
            num_frames = count_frames(video_dir)

            # skip tiny videos
            if num_frames < CLIP_LEN:
                continue

            # sliding window clips
            for start in range(0, num_frames - CLIP_LEN + 1, STRIDE):
                end = start + CLIP_LEN
                rows.append([
                    class_name,
                    class_to_id[class_name],
                    video_dir.name,
                    str(video_dir),
                    start,
                    end,
                    num_frames
                ])

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "class_id", "video_id", "video_dir", "start", "end", "num_frames"])
        writer.writerows(rows)

    print(f"[DONE] Wrote {len(rows)} clips to: {OUT_CSV}")
    print(f"[INFO] Classes ({len(classes)}): {classes}")


if __name__ == "__main__":
    main()
