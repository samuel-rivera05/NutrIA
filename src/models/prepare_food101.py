"""
Prepare Food-101 dataset for YOLO training (synthetic full-image bboxes)

This script downloads the Food-101 dataset, unpacks it and creates a
YOLO-style dataset where each image has a single bounding box covering
the entire image. This is a pragmatic way to train a detector when only
classification annotations exist (the model will learn to localize the
food roughly at image-level).

Usage:
    python src/models/prepare_food101.py --out /path/to/output

Outputs (under `out`):
    images/train/...
    images/val/...
    labels/train/...
    labels/val/...
    data.yaml

Notes:
- The script assumes you have internet access to download the dataset
  from the public URL. If behind a proxy or using a mirror, set
  `FOOD101_URL` environment variable.
- Full-image bbox: `class_id 0.5 0.5 1.0 1.0` (x_center,y_center,width,height, normalized)
"""

import argparse
import os
import tarfile
import shutil
import logging
from pathlib import Path
from urllib.request import urlretrieve

FOOD101_URL = os.environ.get('FOOD101_URL', 'http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz')

logger = logging.getLogger('prepare_food101')
logging.basicConfig(level=logging.INFO)


def download_and_extract(dest_dir: Path, url: str = FOOD101_URL) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dest_dir / 'food-101.tar.gz'

    if not archive_path.exists():
        logger.info('Downloading Food-101 from %s', url)
        urlretrieve(url, archive_path)
        logger.info('Downloaded to %s', archive_path)
    else:
        logger.info('Archive already exists: %s', archive_path)

    logger.info('Extracting...')
    with tarfile.open(archive_path, 'r:gz') as tf:
        tf.extractall(path=dest_dir)

    extracted = dest_dir / 'food-101'
    if not extracted.exists():
        raise RuntimeError('Extraction failed: expected folder food-101')

    return extracted


def create_yolo_structure(food101_dir: Path, out_dir: Path):
    images_dir = food101_dir / 'images'
    meta_dir = food101_dir / 'meta'

    if not images_dir.exists() or not meta_dir.exists():
        raise RuntimeError('Invalid Food-101 structure (images/ or meta/ missing)')

    # Read train/test splits
    train_txt = meta_dir / 'train.txt'
    test_txt = meta_dir / 'test.txt'

    train_items = [line.strip() for line in train_txt.read_text().splitlines() if line.strip()]
    test_items = [line.strip() for line in test_txt.read_text().splitlines() if line.strip()]

    # Build names list (classes folder names under images)
    classes = sorted([p.name for p in images_dir.iterdir() if p.is_dir()])
    class_to_id = {c: i for i, c in enumerate(classes)}

    logger.info('Found %d classes', len(classes))

    # Prepare output folders
    imgs_out_train = out_dir / 'images' / 'train'
    imgs_out_val = out_dir / 'images' / 'val'
    labels_out_train = out_dir / 'labels' / 'train'
    labels_out_val = out_dir / 'labels' / 'val'

    for p in [imgs_out_train, imgs_out_val, labels_out_train, labels_out_val]:
        p.mkdir(parents=True, exist_ok=True)

    # Copy images and create labels (full-image bbox)
    def process_list(items, imgs_dest, labels_dest):
        for item in items:
            # item like 'class_name/imagename'
            src_path = images_dir / item
            if not src_path.exists():
                logger.warning('Missing image: %s', src_path)
                continue
            dst_img = imgs_dest / src_path.name
            shutil.copy2(src_path, dst_img)

            cls = item.split('/')[0]
            cls_id = class_to_id.get(cls, 0)

            # full-image bbox normalized
            label_line = f"{cls_id} 0.5 0.5 1.0 1.0\n"
            label_path = labels_dest / (src_path.stem + '.txt')
            label_path.write_text(label_line)

    process_list(train_items, imgs_out_train, labels_out_train)
    process_list(test_items, imgs_out_val, labels_out_val)

    # Write data.yaml
    data_yaml = out_dir / 'data.yaml'
    names_list = ', '.join([f"'{c}'" for c in classes])
    data_yaml.write_text('\n'.join([
        f"train: {imgs_out_train.resolve()}",
        f"val: {imgs_out_val.resolve()}",
        f"nc: {len(classes)}",
        f"names: [{names_list}]"
    ]))

    logger.info('Created YOLO dataset at %s', out_dir)
    return data_yaml


def main():
    parser = argparse.ArgumentParser(description='Prepare Food-101 for YOLO (full-image bboxes)')
    parser.add_argument('--out', type=str, required=True, help='Output folder for YOLO dataset')
    parser.add_argument('--workdir', type=str, default='data', help='Working directory to download/extract')
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    outdir = Path(args.out).resolve()

    extracted = download_and_extract(workdir)
    data_yaml = create_yolo_structure(extracted, outdir)
    print('data_yaml:', data_yaml)


if __name__ == '__main__':
    main()
