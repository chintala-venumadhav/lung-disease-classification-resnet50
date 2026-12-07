"""
split_dataset.py
-----------------
STEP 3: Train / Validation / Test split.

The COVID-19 Radiography Dataset (as downloaded from Kaggle) looks like this:

    COVID-19_Radiography_Dataset/
        COVID/images/*.png
        Lung_Opacity/images/*.png
        Normal/images/*.png
        Viral Pneumonia/images/*.png

This script:
  1. Reads every class folder from the raw dataset.
  2. Splits the images into train (70%), val (15%), test (15%).
  3. Copies them into data/train/<class>, data/val/<class>, data/test/<class>.

Run:
    python src/split_dataset.py

Expected output:
    data/train/COVID/..., data/val/COVID/..., data/test/COVID/... (and same
    for the other 3 classes), plus a printed summary table of image counts.
"""

import os
import sys
import shutil
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# The dataset on Kaggle stores the actual images inside an "images" sub-folder
# per class, and uses a space in "Viral Pneumonia". We normalize both here.
RAW_FOLDER_MAP = {
    "COVID": "COVID",
    "Lung_Opacity": "Lung_Opacity",
    "Normal": "Normal",
    "Viral_Pneumonia": "Viral Pneumonia",
}


def find_images_folder(class_raw_name):
    """
    Some Kaggle versions store images directly inside the class folder,
    others store them inside class_folder/images/. This function checks both.
    """
    class_dir = os.path.join(config.RAW_DATASET_DIR, class_raw_name)
    images_subdir = os.path.join(class_dir, "images")
    if os.path.isdir(images_subdir):
        return images_subdir
    return class_dir


def list_image_files(folder):
    valid_ext = (".png", ".jpg", ".jpeg")
    return [f for f in os.listdir(folder) if f.lower().endswith(valid_ext)]


def split_list(files, train_ratio, val_ratio):
    random.shuffle(files)
    n = len(files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]
    return train_files, val_files, test_files


def copy_files(files, src_folder, dst_folder):
    os.makedirs(dst_folder, exist_ok=True)
    for fname in files:
        shutil.copy2(os.path.join(src_folder, fname), os.path.join(dst_folder, fname))


def main():
    random.seed(config.SEED)

    if not os.path.isdir(config.RAW_DATASET_DIR):
        print(f"ERROR: Raw dataset not found at: {config.RAW_DATASET_DIR}")
        print("Download the dataset first and place it in the 'dataset/' folder.")
        print("See README.md -> Step 1: Dataset Setup.")
        return

    summary = []

    for class_name in config.CLASS_NAMES:
        raw_name = RAW_FOLDER_MAP[class_name]
        src_folder = find_images_folder(raw_name)

        if not os.path.isdir(src_folder):
            print(f"WARNING: Could not find folder for class '{class_name}' "
                  f"(looked in {src_folder}). Skipping.")
            continue

        files = list_image_files(src_folder)
        if len(files) == 0:
            print(f"WARNING: No images found for class '{class_name}' in {src_folder}.")
            continue

        train_files, val_files, test_files = split_list(
            files, config.TRAIN_RATIO, config.VAL_RATIO
        )

        copy_files(train_files, src_folder, os.path.join(config.TRAIN_DIR, class_name))
        copy_files(val_files, src_folder, os.path.join(config.VAL_DIR, class_name))
        copy_files(test_files, src_folder, os.path.join(config.TEST_DIR, class_name))

        summary.append((class_name, len(train_files), len(val_files), len(test_files)))
        print(f"{class_name}: {len(files)} images -> "
              f"train={len(train_files)}, val={len(val_files)}, test={len(test_files)}")

    print("\n===== SPLIT SUMMARY =====")
    print(f"{'Class':<18}{'Train':<10}{'Val':<10}{'Test':<10}")
    for row in summary:
        print(f"{row[0]:<18}{row[1]:<10}{row[2]:<10}{row[3]:<10}")
    print("Done. Data saved under the 'data/' folder.")


if __name__ == "__main__":
    main()
