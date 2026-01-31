from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from src.datasets.video_dataset import VideoClipDataset
from src.models.cnn_baseline import CNNTemporalAvg


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[INFO] device:", device)

    project_root = Path(__file__).resolve().parents[1]

    # ImageNet normalization for pretrained ResNet
    transform = transforms.Compose([
        transforms.ToTensor(),  # converts PIL -> (C,H,W) float in [0,1]
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_ds = VideoClipDataset(
        index_csv=str(project_root / "data" / "index.csv"),
        split_videos_txt=str(project_root / "data" / "splits" / "train_videos.txt"),
        clip_len=16,
        transform=transform,
    )

    val_ds = VideoClipDataset(
        index_csv=str(project_root / "data" / "index.csv"),
        split_videos_txt=str(project_root / "data" / "splits" / "val_videos.txt"),
        clip_len=16,
        transform=transform,
    )

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=0)

    model = CNNTemporalAvg(num_classes=6).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    epochs = 3

    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for clips, labels in train_loader:
            clips = clips.to(device)        # (B,T,C,H,W)
            labels = labels.to(device)      # (B,)

            logits = model(clips)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * clips.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += clips.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        # ---- val ----
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for clips, labels in val_loader:
                clips = clips.to(device)
                labels = labels.to(device)

                logits = model(clips)
                loss = criterion(logits, labels)

                v_loss += loss.item() * clips.size(0)
                preds = logits.argmax(dim=1)
                v_correct += (preds == labels).sum().item()
                v_total += clips.size(0)

        val_loss = v_loss / v_total
        val_acc = v_correct / v_total

        print(f"Epoch {epoch}: "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}")


if __name__ == "__main__":
    main()
