"""Synthetic training data and YOLOv8 inference for NeuroVision.

Cutouts are expected under ``cutouts/{person,phone,hand_wave}/*.png``. Each
PNG should have a transparent background. The generated labels use YOLO format.
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

CLASSES = {"person": 0, "phone": 1, "hand_wave": 2}


class SyntheticDataGenerator:
    def __init__(self, cutouts_dir: str | Path = "cutouts", output_dir: str | Path = "dataset"):
        self.output_dir = Path(output_dir)
        self.cutouts_dir = Path(cutouts_dir)
        self.cutouts = {
            name: sorted((self.cutouts_dir / name).glob("*.png")) for name in CLASSES
        }
        for split in ("train", "val"):
            (self.output_dir / split / "images").mkdir(parents=True, exist_ok=True)
            (self.output_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    def generate_disaster_scenes(self, num_samples: int = 100, seed: int | None = None) -> None:
        if num_samples < 2:
            raise ValueError("num_samples must be at least 2 to create train and val splits")
        missing = [name for name, files in self.cutouts.items() if not files]
        if missing:
            raise FileNotFoundError(
                f"No PNG cutouts found for {', '.join(missing)} under {self.cutouts_dir}. "
                "Add transparent PNGs to cutouts/<class>/ first."
            )
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        train_samples = max(1, int(num_samples * 0.8))
        for split, count in (("train", train_samples), ("val", num_samples - train_samples)):
            for idx in range(count):
                self.create_sample(idx, split)

    def create_sample(self, idx: int, split: str) -> None:
        image = self.create_disaster_background()
        annotations = []
        probabilities = {"person": 0.7, "phone": 0.5, "hand_wave": 0.3}
        for name, probability in probabilities.items():
            if random.random() < probability and self.cutouts[name]:
                bbox = self.add_cutout(image, name)
                if bbox is not None:
                    annotations.append(self.create_annotation(CLASSES[name], bbox, image.shape))

        stem = f"sample_{idx:06d}"
        cv2.imwrite(str(self.output_dir / split / "images" / f"{stem}.jpg"), image)
        with (self.output_dir / split / "labels" / f"{stem}.txt").open("w", encoding="utf-8") as f:
            for ann in annotations:
                f.write("{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n".format(**ann))

    @staticmethod
    def create_disaster_background() -> np.ndarray:
        height, width = 480, 640
        image = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(random.randint(10, 30)):
            x1, y1 = random.randint(0, width - 50), random.randint(0, height - 50)
            x2 = min(width - 1, x1 + random.randint(20, 100))
            y2 = min(height - 1, y1 + random.randint(20, 100))
            cv2.rectangle(image, (x1, y1), (x2, y2), tuple(random.randint(50, 150) for _ in range(3)), -1)
        for _ in range(random.randint(5, 15)):
            center = (random.randint(50, width - 50), random.randint(50, height - 50))
            cv2.circle(image, center, random.randint(10, 40), tuple(random.randint(80, 120) for _ in range(3)), -1)
        yy, xx = np.mgrid[:height, :width]
        light_x, light_y = random.uniform(0.2, 0.8) * width, random.uniform(0.2, 0.8) * height
        distance = np.sqrt((xx - light_x) ** 2 + (yy - light_y) ** 2)
        brightness = np.clip(255 - distance * 0.5, 0, 255) * 0.3
        overlay = np.repeat(brightness[:, :, None], 3, axis=2).astype(np.uint8)
        image = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        noise = np.random.normal(0, 10, image.shape).astype(np.int16)
        return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def add_cutout(self, image: np.ndarray, obj_type: str) -> tuple[int, int, int, int] | None:
        height, width = image.shape[:2]
        cutout = Image.open(random.choice(self.cutouts[obj_type])).convert("RGBA")
        cutout.thumbnail((width, height), Image.Resampling.LANCZOS)
        alpha = np.asarray(cutout.getchannel("A"))
        ys, xs = np.where(alpha > 0)
        if not len(xs):
            return None
        cw, ch = cutout.size
        x, y = random.randint(0, width - cw), random.randint(0, height - ch)
        base = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        base.paste(cutout, (x, y), cutout)
        image[:] = cv2.cvtColor(np.asarray(base), cv2.COLOR_RGB2BGR)
        return x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1

    @staticmethod
    def create_annotation(class_id: int, bbox: tuple[int, int, int, int], shape: tuple[int, ...]) -> dict:
        height, width = shape[:2]
        x1, y1, x2, y2 = bbox
        return {
            "class_id": class_id,
            "x_center": ((x1 + x2) / 2) / width,
            "y_center": ((y1 + y2) / 2) / height,
            "width": (x2 - x1) / width,
            "height": (y2 - y1) / height,
        }


class DroneDetector:
    def __init__(self, model_path: str | None = None):
        self.model = YOLO(model_path or "yolov8n.pt")

    @staticmethod
    def create_custom_dataset(dataset_dir: str | Path = "dataset") -> str:
        root = Path(dataset_dir).resolve()
        config = {
            "path": str(root),
            "train": "train/images",
            "val": "val/images",
            "names": {0: "person", 1: "phone", 2: "hand_wave"},
        }
        config_path = root.parent / "dataset.yaml"
        with config_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        return str(config_path)

    def train_model(self, epochs: int = 10, dataset_dir: str | Path = "dataset"):
        if epochs < 1:
            raise ValueError("epochs must be positive")
        dataset_yaml = self.create_custom_dataset(dataset_dir)
        return self.model.train(
            data=dataset_yaml,
            epochs=epochs,
            imgsz=320,
            batch=8,
            device=0 if __import__("torch").cuda.is_available() else "cpu",
            project="drone_detection",
            name="disaster_detection",
        )

    def predict(self, frame: np.ndarray, conf: float = 0.25):
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty image")
        return self.model.predict(source=frame, conf=conf, verbose=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="generate synthetic YOLO dataset")
    generate.add_argument("--samples", type=int, default=100)
    generate.add_argument("--seed", type=int, default=None)
    generate.add_argument("--cutouts", default="cutouts")
    train = sub.add_parser("train", help="train YOLOv8 on dataset/")
    train.add_argument("--epochs", type=int, default=10)
    detect = sub.add_parser("detect", help="run detection on an image")
    detect.add_argument("image")
    detect.add_argument("--model", default="yolov8n.pt")
    detect.add_argument("--output", default="prediction.jpg")
    args = parser.parse_args()

    if args.command == "generate":
        SyntheticDataGenerator(args.cutouts).generate_disaster_scenes(args.samples, args.seed)
        print(f"Generated {args.samples} samples under dataset/")
    elif args.command == "train":
        DroneDetector().train_model(args.epochs)
    else:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        detector = DroneDetector(args.model)
        annotated = detector.predict(frame)[0].plot()
        if not cv2.imwrite(args.output, annotated):
            raise OSError(f"Could not write output image: {args.output}")
        print(f"Saved prediction to {args.output}")


if __name__ == "__main__":
    os.environ.setdefault("WANDB_MODE", "disabled")
    main()
