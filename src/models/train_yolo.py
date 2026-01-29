"""
Training helper for YOLO (Ultralytics)

Usage:
    python src/models/train_yolo.py --data data.yaml --epochs 50 --batch 16 --img 640

`data.yaml` should follow YOLOv8 format:
train: /path/to/train/images
val: /path/to/val/images
nc: <num_classes>
names: ["class1", "class2", ...]

This script is a thin wrapper around `ultralytics.YOLO(...).train()` so you
can call it from CI or a scheduler. It saves best weights to `runs/train`.
"""

import argparse
import logging
import os
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Train YOLO model (Ultralytics)')
    parser.add_argument('--data', type=str, required=True, help='Path to data.yaml')
    parser.add_argument('--model', type=str, default='yolov8n.pt', help='Base model checkpoint')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--img', type=int, default=640)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--project', type=str, default='runs/train')
    parser.add_argument('--name', type=str, default='nutrivision')
    parser.add_argument('--cache', action='store_true', help='Cache dataset for faster training')
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.data):
        logger.error('Data YAML not found: %s', args.data)
        raise SystemExit(1)

    logger.info('Loading model: %s', args.model)
    model = YOLO(args.model)

    logger.info('Starting training: epochs=%s batch=%s img=%s', args.epochs, args.batch, args.img)

    result = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.img,
        lr0=args.lr,
        project=args.project,
        name=args.name,
        cache=args.cache,
        pretrained=True
    )

    logger.info('Training finished. Results: %s', result)


if __name__ == '__main__':
    main()
