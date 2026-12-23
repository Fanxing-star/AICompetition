"""路径与归一化常量。

提交包内不绑定固定盘符：数据根目录由环境变量 GLAUCOMA_DATA_ROOT 或命令行参数给出，
predict_and_cost.py 只使用本文件中的归一化常量与模型常量。
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("GLAUCOMA_DATA_ROOT", "."))
TRAIN_CSV = DATA_ROOT / "train.csv"
VALID_CSV = DATA_ROOT / "valid.csv"
TEST_CSV = DATA_ROOT / "test.csv"
TRAIN_DIR = DATA_ROOT / "train"
VALID_DIR = DATA_ROOT / "valid"
TEST_DIR = DATA_ROOT / "test"

RUNS_DIR = Path(os.environ.get("GLAUCOMA_RUNS_DIR", "runs"))
LOGS_DIR = Path(os.environ.get("GLAUCOMA_LOGS_DIR", "logs"))

IMAGE_SIZE = 512
BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 42

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NUM_CLASSES = 2
CLASS_NAMES = ("negative", "glaucoma")
