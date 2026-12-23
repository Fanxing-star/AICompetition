from pathlib import Path

DATA_ROOT = Path(r"E:\AICompetition\glaucoma_first\glaucoma_first")
TRAIN_CSV = DATA_ROOT / "train.csv"
VALID_CSV = DATA_ROOT / "valid.csv"
TEST_CSV = DATA_ROOT / "test.csv"
TRAIN_DIR = DATA_ROOT / "train"
VALID_DIR = DATA_ROOT / "valid"
TEST_DIR = DATA_ROOT / "test"

RUNS_DIR = Path(r"E:\AICompetition\runs")
LOGS_DIR = Path(r"E:\AICompetition\logs")

IMAGE_SIZE = 512
BATCH_SIZE = 16
NUM_WORKERS = 8
SEED = 42

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NUM_CLASSES = 2
CLASS_NAMES = ("negative", "glaucoma")
