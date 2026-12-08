"""
config.py
---------
Central place for all paths and settings used across the project.
Change values here instead of hunting through every script.
"""

import os

# ---- Base paths ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

_LOCAL_RAW_DATASET_DIR = os.path.join(BASE_DIR, "dataset", "COVID-19_Radiography_Dataset")
_EXTERNAL_RAW_DATASET_DIR = r"D:\archive (1)\COVID-19_Radiography_Dataset"
RAW_DATASET_DIR = (
    _LOCAL_RAW_DATASET_DIR
    if os.path.isdir(_LOCAL_RAW_DATASET_DIR)
    else _EXTERNAL_RAW_DATASET_DIR
)

DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SAVED_MODELS_DIR = os.path.join(OUTPUT_DIR, "saved_models")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")

# ---- Classes ----
# These must exactly match the sub-folder names inside the dataset.
CLASS_NAMES = ["COVID", "Lung_Opacity", "Normal", "Viral_Pneumonia"]
NUM_CLASSES = len(CLASS_NAMES)

# ---- Image / training settings ----
IMG_SIZE = (224, 224)      # required input size for ResNet50 / DenseNet121
IMG_CHANNELS = 3
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4

# Train / val / test split ratios (must add up to 1.0)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random seed for reproducibility
SEED = 42
