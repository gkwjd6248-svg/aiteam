"""정형 데이터 신경망(MLP) 학습 — GBM 앙상블 다양성용 보조 모델.
당일 TODO 표시된 부분만 실제 데이터에 맞게 채우면 바로 실행 가능.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from torch.utils.data import DataLoader
import torch.nn as nn

from src.utils import set_seed
from src.datasets import TabularDataset
from src.models import TabularMLP
from src.engine import fit, predict
from src.metrics import rmse

# ===== TODO: 여기만 수정 =====
TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
SUB_PATH = "data/sample_submission.csv"
TARGET_COL = "target"
CAT_COLS = []      # 범주형 컬럼명
NUM_COLS = []      # 수치형 컬럼명 (비워두면 TARGET/CAT 제외 전체 자동 사용)
SEED = 42
# =============================

set_seed(SEED)

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
sub = pd.read_csv(SUB_PATH)

if not NUM_COLS:
    NUM_COLS = [c for c in train.columns if c not in CAT_COLS + [TARGET_COL]]

# 범주형 라벨인코딩 (train/test 합쳐서 fit, 학습 데이터에 없는 카테고리 대비)
cardinalities = []
for c in CAT_COLS:
    le = LabelEncoder()
    combined = pd.concat([train[c], test[c]]).astype(str)
    le.fit(combined)
    train[c] = le.transform(train[c].astype(str))
    test[c] = le.transform(test[c].astype(str))
    cardinalities.append(len(le.classes_))

# 수치형 정규화 (train으로 fit, 회귀면 타겟도 정규화 권장)
scaler = StandardScaler()
train[NUM_COLS] = scaler.fit_transform(train[NUM_COLS])
test[NUM_COLS] = scaler.transform(test[NUM_COLS])

tr_df, va_df = train_test_split(train, test_size=0.2, random_state=SEED)

train_ds = TabularDataset(tr_df, NUM_COLS, CAT_COLS, TARGET_COL)
val_ds = TabularDataset(va_df, NUM_COLS, CAT_COLS, TARGET_COL)
test_ds = TabularDataset(test, NUM_COLS, CAT_COLS, target_col=None)

train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

model = TabularMLP(num_dim=len(NUM_COLS), cat_cardinalities=cardinalities)

model, best_score = fit(
    model,
    train_loader,
    val_loader,
    epochs=100,
    lr=1e-3,
    patience=8,
    metric_fn=rmse,          # 대회 지표에 맞게 교체 (분류면 metrics.macro_f1 등)
    minimize=True,
    criterion=nn.MSELoss(),  # 분류면 nn.CrossEntropyLoss()로 교체
)
print(f"best val score: {best_score:.4f}")

test_preds = predict(model, test_loader)
sub[TARGET_COL] = test_preds
sub.to_csv("submissions/nn_submission.csv", index=False)
print("saved submissions/nn_submission.csv")
