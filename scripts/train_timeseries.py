"""시계열 회귀 신경망(LSTM) 학습 — GBM+lag feature로 부족할 때만 사용.
당일 TODO 표시된 부분만 실제 데이터에 맞게 채우면 바로 실행 가능.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
import torch.nn as nn

from src.utils import set_seed
from src.datasets import make_windows, SeqDataset
from src.models import LSTMRegressor
from src.engine import fit, predict
from src.metrics import rmse

# ===== TODO: 여기만 수정 =====
TRAIN_PATH = "data/train.csv"   # 시간순 정렬되어 있어야 함
FEATURE_COLS = []   # 타겟을 제외한 피처 컬럼
TARGET_COL = "target"
WINDOW = 14         # 과거 며칠(또는 시점)을 볼지
HORIZON = 1         # 며칠 뒤를 예측할지
SEED = 42
VAL_RATIO = 0.2     # 시간 순서 유지, 뒤쪽 구간을 검증에 사용
# =============================

set_seed(SEED)

df = pd.read_csv(TRAIN_PATH)
cols = FEATURE_COLS + [TARGET_COL]  # 마지막 컬럼이 타겟이 되도록 순서 고정

scaler = StandardScaler()
arr = scaler.fit_transform(df[cols])  # 주의: 실제로는 train 구간만으로 fit해야 함(leakage 방지)

X, y = make_windows(arr, WINDOW, HORIZON)

split = int(len(X) * (1 - VAL_RATIO))  # 시간 순서 유지 (랜덤 분할 금지)
X_tr, X_va = X[:split], X[split:]
y_tr, y_va = y[:split], y[split:]

train_loader = DataLoader(SeqDataset(X_tr, y_tr), batch_size=128, shuffle=True)
val_loader = DataLoader(SeqDataset(X_va, y_va), batch_size=128, shuffle=False)

model = LSTMRegressor(n_features=len(cols))

model, best_score = fit(
    model,
    train_loader,
    val_loader,
    epochs=100,
    lr=1e-3,
    patience=8,
    metric_fn=rmse,
    minimize=True,
    criterion=nn.MSELoss(),
)
print(f"best val score: {best_score:.4f}")

# 추론 시 test 구간에 대해 동일한 make_windows + scaler.transform 적용 후
# src.engine.predict(model, test_loader) 사용
