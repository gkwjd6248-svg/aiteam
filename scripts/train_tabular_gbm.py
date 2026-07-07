"""정형 데이터 1순위 베이스라인: LightGBM/XGBoost/CatBoost + KFold.
당일 TODO 표시된 부분만 실제 데이터에 맞게 채우면 바로 실행 가능.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold  # 그룹/시간 leakage 있으면 GroupKFold로 교체
from sklearn.metrics import mean_squared_error  # 대회 지표에 맞게 교체

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor  # 분류면 CatBoostClassifier로 교체

# ===== TODO: 여기만 수정 =====
TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
SUB_PATH = "data/sample_submission.csv"
TARGET_COL = "target"
CAT_COLS = []  # 범주형 컬럼명 리스트
N_SPLITS = 5
SEED = 42
# =============================

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
sub = pd.read_csv(SUB_PATH)

feature_cols = [c for c in train.columns if c not in [TARGET_COL]]
X = train[feature_cols]
y = train[TARGET_COL]
X_test = test[feature_cols]

for c in CAT_COLS:
    X[c] = X[c].astype("category")
    X_test[c] = X_test[c].astype("category")


def metric(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)  # RMSE 예시


kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_preds = {"lgb": np.zeros(len(X)), "xgb": np.zeros(len(X)), "cat": np.zeros(len(X))}
test_preds = {"lgb": np.zeros(len(X_test)), "xgb": np.zeros(len(X_test)), "cat": np.zeros(len(X_test))}

for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

    # --- LightGBM ---
    lgb_model = lgb.LGBMRegressor(
        n_estimators=2000, learning_rate=0.03, num_leaves=31, random_state=SEED
    )
    lgb_model.fit(
        X_tr, y_tr, eval_set=[(X_va, y_va)],
        categorical_feature=CAT_COLS or "auto",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    oof_preds["lgb"][va_idx] = lgb_model.predict(X_va)
    test_preds["lgb"] += lgb_model.predict(X_test) / N_SPLITS

    # --- XGBoost --- (범주형은 원핫/라벨인코딩 필요 시 사전 처리)
    xgb_model = xgb.XGBRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=6,
        random_state=SEED, enable_categorical=True, tree_method="hist",
    )
    xgb_model.fit(
        X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False,
    )
    oof_preds["xgb"][va_idx] = xgb_model.predict(X_va)
    test_preds["xgb"] += xgb_model.predict(X_test) / N_SPLITS

    # --- CatBoost ---
    cat_model = CatBoostRegressor(
        iterations=2000, learning_rate=0.03, depth=6,
        cat_features=CAT_COLS, random_seed=SEED, verbose=False,
    )
    cat_model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=100)
    oof_preds["cat"][va_idx] = cat_model.predict(X_va)
    test_preds["cat"] += cat_model.predict(X_test) / N_SPLITS

    print(f"[fold {fold}] lgb={metric(y_va, oof_preds['lgb'][va_idx]):.4f} "
          f"xgb={metric(y_va, oof_preds['xgb'][va_idx]):.4f} "
          f"cat={metric(y_va, oof_preds['cat'][va_idx]):.4f}")

for name in oof_preds:
    print(f"{name} OOF score: {metric(y, oof_preds[name]):.4f}")

# 단순 평균 앙상블 (필요시 가중치 조정 또는 스태킹으로 교체)
final_test_pred = (test_preds["lgb"] + test_preds["xgb"] + test_preds["cat"]) / 3

sub[TARGET_COL] = final_test_pred
sub.to_csv("submissions/gbm_submission.csv", index=False)
print("saved submissions/gbm_submission.csv")
