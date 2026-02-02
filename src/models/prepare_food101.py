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
        logger.info('📥 Downloading Food-101 from %s (~5.5 GB)...', url)
        urlretrieve(url, archive_path)
        logger.info('Downloaded to %s', archive_path)
    else:
        logger.info('✅ Archive already exists: %s', archive_path)
    
    # Verify archive size
    size_gb = archive_path.stat().st_size / (1024**3)
    logger.info(f'Archive size: {size_gb:.2f} GB')
    if size_gb < 1:
        raise RuntimeError(f'Archive too small ({size_gb:.2f} GB), download may have failed')

    logger.info('📦 Extracting...')
    with tarfile.open(archive_path, 'r:gz') as tf:
        tf.extractall(path=dest_dir)

    # Check what was extracted
    extracted = dest_dir / 'food-101'
    if not extracted.exists():
        # List what's actually there
        logger.error('Extraction may have failed. Contents of %s:', dest_dir)
        for item in dest_dir.iterdir():
            logger.error('  - %s', item.name)
        raise RuntimeError('Extraction failed: expected folder food-101')
    
    # Verify images folder
    images_dir = extracted / 'images'
    if not images_dir.exists():
        logger.error('Missing images/ folder in extracted archive')
        raise RuntimeError('Invalid Food-101 structure')
    
    img_count = len(list(images_dir.glob('*/*.jpg'))) + len(list(images_dir.glob('*/*.JPG')))
    logger.info(f'✅ Extracted successfully. Found ~{img_count} images.')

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
    
    # Debug: show sample item and check if it exists
    if train_items:
        sample = train_items[0]
        sample_path = images_dir / (sample + '.jpg')
        logger.info(f'Debug: sample item="{sample}"')
        logger.info(f'Debug: looking for {sample_path}')
        logger.info(f'Debug: exists? {sample_path.exists()}')
        
        # Try without .jpg extension (might already be in item)
        alt_sample_path = images_dir / sample
        logger.info(f'Debug: trying {alt_sample_path}')
        logger.info(f'Debug: exists? {alt_sample_path.exists()}')
        
        # List first few items from images dir
        try:
            first_items = list(images_dir.iterdir())[:3]
            logger.info(f'Debug: first items in images_dir: {[p.name for p in first_items]}')
        except Exception as e:
            logger.error(f'Debug: error listing: {e}')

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

    # Build lookup sets for train/val (items are like 'class_name/imagename')
    train_set = set(train_items)
    val_set = set(test_items)

    train_proc = val_proc = train_miss = val_miss = 0

    # Iterate over all images under images_dir and assign to train/val based on lookup
    for img_path in images_dir.rglob('*'):
        if not img_path.is_file():
            continue
        # Relative key like 'class_name/imagename' (without extension)
        try:
            rel = img_path.relative_to(images_dir)
            parts = rel.parts
            if len(parts) < 2:
                continue
            class_name = parts[0]
            img_name = parts[1]
            stem = Path(img_name).stem
            key = f"{class_name}/{stem}"
        except Exception:
            continue

        # Decide destination
        if key in train_set:
            dst_img = imgs_out_train / img_path.name
            dst_label = labels_out_train / (stem + '.txt')
            train_proc += 1
        elif key in val_set:
            dst_img = imgs_out_val / img_path.name
            dst_label = labels_out_val / (stem + '.txt')
            val_proc += 1
        else:
            # Not in splits, skip
            continue

        # Copy image and write label
        try:
            shutil.copy2(img_path, dst_img)
            cls_id = class_to_id.get(class_name, 0)
            dst_label.write_text(f"{cls_id} 0.5 0.5 1.0 1.0\n")
        except Exception as e:
            logger.debug('Failed to copy %s -> %s: %s', img_path, dst_img, e)
            if key in train_set:
                train_miss += 1
            elif key in val_set:
                val_miss += 1

    # Write data.yaml (prefer PyYAML if available for a clean list format)
    data_yaml = out_dir / 'data.yaml'
    try:
        import yaml

        data = {
            'train': str(imgs_out_train.resolve()),
            'val': str(imgs_out_val.resolve()),
            'nc': len(classes),
            'names': classes,
        }
        data_yaml.write_text(yaml.safe_dump(data, sort_keys=False))
    except Exception:
        names_list = ', '.join([f"'{c}'" for c in classes])
        data_yaml.write_text('\n'.join([
            f"train: {imgs_out_train.resolve()}",
            f"val: {imgs_out_val.resolve()}",
            f"nc: {len(classes)}",
            f"names: [{names_list}]"
        ]))

    logger.info('Created YOLO dataset at %s', out_dir)
    
    # Print summary
    total_proc = train_proc + val_proc
    total_miss = train_miss + val_miss
    pct_ok = 100 * total_proc / (total_proc + total_miss) if (total_proc + total_miss) > 0 else 0
    
    print(f'\n📊 DATASET SUMMARY')
    print(f'  Total processed: {total_proc}')
    print(f'  Total missing: {total_miss}')
    print(f'  Success rate: {pct_ok:.1f}%')
    print(f'  data.yaml: {data_yaml}\n')
    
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
