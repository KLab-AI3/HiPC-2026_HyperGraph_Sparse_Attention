"""Lazy local image loading with explicit class IDs and validation transforms."""

import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps


class ImageNet:
    def __init__(self, root, size, classes=1000, mapping=None, limit=None, crop_pct=0.875):
        self.entries = []
        root = Path(root).resolve()
        if root.is_file():
            with root.open(encoding="utf-8", newline="") as f:
                for item in csv.DictReader(f):
                    p = (root.parent / item["path"]).resolve()
                    self.entries.append((p, int(item["label"])))
                    if limit is not None and len(self.entries) >= limit:
                        break
        elif root.is_dir():
            dirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
            if mapping:
                ids = json.loads(Path(mapping).read_text())
            elif len(dirs) == classes:
                ids = {d.name: i for i, d in enumerate(dirs)}
            else:
                raise ValueError(
                    "subset or flat folder needs class_to_idx.json or a path,label CSV"
                )
            if (
                any(d.name not in ids for d in dirs)
                or len(set(ids.values())) != len(ids)
                or any(type(v) is not int or v < 0 or v >= classes for v in ids.values())
            ):
                raise ValueError("invalid or incomplete class-to-index mapping")
            for d in dirs:
                for p in sorted(d.iterdir()):
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file():
                        self.entries.append((p, ids[d.name]))
                    if limit is not None and len(self.entries) >= limit:
                        break
                if limit is not None and len(self.entries) >= limit:
                    break
        else:
            raise FileNotFoundError(root)
        if not 0 < crop_pct <= 1 or size < 1:
            raise ValueError("invalid crop or resolution")
        if any(not 0 <= label < classes for _, label in self.entries):
            raise ValueError("class IDs must be zero-based and within the classifier output")
        self.size = size
        self.short = round(size / crop_pct)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        path, label = self.entries[i]
        with Image.open(path) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")
            w, h = image.size
            ratio = self.short / min(w, h)
            image = image.resize((round(w * ratio), round(h * ratio)), Image.Resampling.BICUBIC)
            x, y = (image.width - self.size) // 2, (image.height - self.size) // 2
            image = image.crop((x, y, x + self.size, y + self.size))
            t = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        t = t.view(self.size, self.size, 3).permute(2, 0, 1).float() / 255
        mean = t.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = t.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        return {"image": ((t - mean) / std).contiguous(), "label": label, "id": path.name}


def sample_image(size):
    """A deterministic signal for testing tensor shapes. It has no ground truth."""
    x = torch.linspace(-1, 1, size)
    yy, xx = torch.meshgrid(x, x, indexing="ij")
    return {"image": torch.stack((xx, yy, xx * yy)), "label": None, "id": "synthetic-grid"}
