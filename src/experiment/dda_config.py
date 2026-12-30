"""Shared defaults for the paired training and development checks."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DDA_DATA_ROOT", PROJECT_ROOT / "data")).resolve()
OUTPUT_ROOT = Path(os.environ.get("DDA_OUTPUT_ROOT", PROJECT_ROOT / "outputs")).resolve()
CIFAR_ROOT = DATA_ROOT / "cifar10"
ROBUSTBENCH_ROOT = DATA_ROOT / "robustbench"
CHECKPOINT_ROOT = OUTPUT_ROOT / "checkpoints"

NUM_CLASSES = 10
PAIR_SEED = 42
FORMAL_SEEDS = (42, 2026, 4220)
SPLIT_SEED = 42
TRAIN_SIZE = 45000
VAL_SIZE = 5000
VALIDATION_VIEW_SEED = 42

KD_TEMPERATURE = 4.0
KD_ALPHA = 0.5
BATCH_SIZE = 128
FORMAL_EPOCHS = 200
INITIAL_LR = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

DEV_TRAIN_IMAGES = 512
DEV_VAL_IMAGES = 256
DEV_EPOCHS = 2

TEACHER_IDS = {
    "T_A": "Kireev2021Effectiveness_AugMixNoJSD",
    "T_AR": "Kireev2021Effectiveness_RLATAugMixNoJSD",
}
GROUP_TEACHERS = {"S0": None, "S_A": "T_A", "S_AR": "T_AR"}
