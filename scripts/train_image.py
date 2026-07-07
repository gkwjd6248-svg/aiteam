"""이미지 분류/회귀 신경망 학습 (timm pretrained backbone).
당일 TODO 표시된 부분만 실제 데이터에 맞게 채우면 바로 실행 가능.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import torch.nn as nn

from src.utils import set_seed
from src.datasets import ImageDataset, build_image_transforms
from src.models import build_image_model
from src.engine import fit, predict
from src.metrics import macro_f1  # 회귀면 metrics.rmse 등으로 교체

# ===== TODO: 여기만 수정 =====
TRAIN_CSV = "data/train.csv"
TEST_CSV = "data/test.csv"
SUB_PATH = "data/sample_submission.csv"
IMG_DIR = "data/images"
FILENAME_COL = "filename"
LABEL_COL = "label"
TARGET_COL = "label"  # 제출 파일에 채울 컬럼명
NUM_CLASSES = 2       # 회귀면 1
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
# =============================

set_seed(SEED)

train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)
sub = pd.read_csv(SUB_PATH)

tr_df, va_df = train_test_split(
    train, test_size=0.2, random_state=SEED,
    stratify=train[LABEL_COL] if NUM_CLASSES > 1 else None,
)

train_tf, val_tf = build_image_transforms(IMG_SIZE)

train_ds = ImageDataset(tr_df, IMG_DIR, FILENAME_COL, LABEL_COL, train_tf)
val_ds = ImageDataset(va_df, IMG_DIR, FILENAME_COL, LABEL_COL, val_tf)
test_ds = ImageDataset(test, IMG_DIR, FILENAME_COL, LABEL_COL, val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

model = build_image_model("efficientnet_b0", num_classes=NUM_CLASSES)

criterion = nn.CrossEntropyLoss() if NUM_CLASSES > 1 else nn.MSELoss()
metric_fn = (lambda yt, yp: macro_f1(yt.long(), yp)) if NUM_CLASSES > 1 else None

model, best_score = fit(
    model,
    train_loader,
    val_loader,
    epochs=15,
    lr=3e-4,
    patience=4,
    metric_fn=metric_fn,
    minimize=(NUM_CLASSES == 1),
    criterion=criterion,
)
print(f"best val score: {best_score:.4f}")

test_preds = predict(model, test_loader)
if NUM_CLASSES > 1:
    test_preds = test_preds.argmax(axis=1)
sub[TARGET_COL] = test_preds
sub.to_csv("submissions/image_submission.csv", index=False)
print("saved submissions/image_submission.csv")
