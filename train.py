"""통합 학습 러너 — config 파일 하나로 알고리즘/데이터셋/모델/하이퍼파라미터를 지정하면
학습부터 제출 파일 생성까지 수행한다.

사용법:
    python train.py --config configs/example_tabular_gbm.yaml
    python train.py --config configs/example_tabular_nn.yaml
    python train.py --config configs/example_image.yaml
    python train.py --config configs/example_timeseries.yaml

config 스키마와 기본값은 src/config.py 참고. 당일에는 configs/*.yaml 의 값만
데이터에 맞게 바꾸면 되고, 아래 학습 코드는 수정할 필요 없다.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.utils import set_seed
from src.metrics import sklearn_metric, get_torch_metric, MINIMIZE
from src.registry import build_gbm, build_nn, build_criterion, GBM_DEFAULTS


# ============================================================
# GBM 경로 (정형 데이터)
# ============================================================
def _make_cv(cfg, X, groups=None):
    from sklearn.model_selection import KFold, GroupKFold
    scheme = cfg["cv"]["scheme"]
    n = cfg["cv"]["n_splits"]
    if scheme == "group":
        return GroupKFold(n_splits=n).split(X, groups=groups)
    if scheme == "time":
        from sklearn.model_selection import TimeSeriesSplit
        return TimeSeriesSplit(n_splits=n).split(X)
    return KFold(n_splits=n, shuffle=True, random_state=cfg["seed"]).split(X)


def _fit_gbm(model, name, X_tr, y_tr, X_va, y_va, cat_cols):
    name = name.lower()
    try:
        if name in ("lightgbm", "lgb", "lgbm"):
            import lightgbm as lgb
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        elif name in ("xgboost", "xgb"):
            model.set_params(early_stopping_rounds=100)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        elif name in ("catboost", "cat"):
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=100)
        else:
            model.fit(X_tr, y_tr)
    except Exception as e:  # 버전차이 등으로 early stopping 실패 시 안전하게 재시도
        print(f"  [warn] {name} early-stopping fit 실패({e}), 기본 fit으로 재시도")
        model.fit(X_tr, y_tr)
    return model


def _gbm_predict(model, X, objective):
    if objective == "classification":
        return model.predict(X)
    return model.predict(X)


def run_gbm(cfg):
    data = cfg["data"]
    target = data["target_col"]
    cat_cols = data["cat_cols"]

    train = pd.read_csv(data["train_path"])
    test = pd.read_csv(data["test_path"])
    sub = pd.read_csv(data["submission_path"])

    feat_cols = data["num_cols"] + cat_cols if data["num_cols"] else \
        [c for c in train.columns if c != target]
    X, y = train[feat_cols].copy(), train[target].values
    X_test = test[feat_cols].copy()

    # 범주형 dtype 지정 (lightgbm/xgboost)
    for c in cat_cols:
        X[c] = X[c].astype("category")
        X_test[c] = X_test[c].astype("category")

    groups = train[cfg["cv"]["group_col"]].values if cfg["cv"]["scheme"] == "group" else None
    model_names = ["lightgbm", "xgboost", "catboost"] if cfg["model"] == "all" else [cfg["model"]]

    oof = {m: np.zeros(len(X)) for m in model_names}
    test_pred = {m: np.zeros(len(X_test)) for m in model_names}
    n_splits = cfg["cv"]["n_splits"]

    splits = list(_make_cv(cfg, X, groups))
    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        for m in model_names:
            params = {**GBM_DEFAULTS.get(m, {}), **cfg["hyperparams"]}
            if m in ("catboost", "cat"):
                params.setdefault("cat_features", cat_cols)
                params.setdefault("random_seed", cfg["seed"])
            elif m in ("xgboost", "xgb"):
                params.setdefault("enable_categorical", True)
                params.setdefault("random_state", cfg["seed"])
            else:
                params.setdefault("random_state", cfg["seed"])
            model = build_gbm(m, cfg["objective"], params)
            model = _fit_gbm(model, m, X_tr, y_tr, X_va, y_va, cat_cols)
            oof[m][va_idx] = _gbm_predict(model, X_va, cfg["objective"])
            test_pred[m] += _gbm_predict(model, X_test, cfg["objective"]) / len(splits)
        msg = " ".join(f"{m}={sklearn_metric(cfg['metric'], y_va, oof[m][va_idx]):.4f}"
                       for m in model_names)
        print(f"[fold {fold}] {msg}")

    for m in model_names:
        print(f"{m} OOF {cfg['metric']}: {sklearn_metric(cfg['metric'], y, oof[m]):.4f}")

    # 앙상블 (여러 모델일 때 단순 평균)
    final = np.mean([test_pred[m] for m in model_names], axis=0)
    if cfg["objective"] == "classification" and len(model_names) > 1:
        final = np.round(final).astype(int)

    sub[target] = final
    out = cfg["output"]["submission_path"]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"saved {out}")


# ============================================================
# 신경망 경로 (tabular / image / timeseries)
# ============================================================
def _build_nn_loaders(cfg):
    """task별로 (train_loader, val_loader, test_loader, sub, data_meta) 반환."""
    from torch.utils.data import DataLoader
    from sklearn.model_selection import train_test_split

    data = cfg["data"]
    task = cfg["task"]
    bs = cfg["train"]["batch_size"]
    nw = cfg["train"]["num_workers"]
    meta = {}

    if task == "tabular":
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from src.datasets import TabularDataset

        train = pd.read_csv(data["train_path"])
        test = pd.read_csv(data["test_path"])
        sub = pd.read_csv(data["submission_path"])
        target, cat_cols = data["target_col"], data["cat_cols"]
        num_cols = data["num_cols"] or [c for c in train.columns if c not in cat_cols + [target]]

        cards = []
        for c in cat_cols:
            le = LabelEncoder().fit(pd.concat([train[c], test[c]]).astype(str))
            train[c] = le.transform(train[c].astype(str))
            test[c] = le.transform(test[c].astype(str))
            cards.append(len(le.classes_))
        scaler = StandardScaler()
        train[num_cols] = scaler.fit_transform(train[num_cols])
        test[num_cols] = scaler.transform(test[num_cols])

        tr_df, va_df = train_test_split(train, test_size=cfg["cv"]["val_ratio"],
                                        random_state=cfg["seed"])
        train_ds = TabularDataset(tr_df, num_cols, cat_cols, target)
        val_ds = TabularDataset(va_df, num_cols, cat_cols, target)
        test_ds = TabularDataset(test, num_cols, cat_cols, target_col=None)
        meta = {"num_dim": len(num_cols), "cat_cardinalities": cards,
                "num_classes": int(train[target].nunique())}

    elif task == "image":
        from src.datasets import ImageDataset, build_image_transforms

        train = pd.read_csv(data["train_path"])
        test = pd.read_csv(data["test_path"])
        sub = pd.read_csv(data["submission_path"])
        target = data["target_col"]
        strat = train[target] if cfg["objective"] == "classification" else None
        tr_df, va_df = train_test_split(train, test_size=cfg["cv"]["val_ratio"],
                                        random_state=cfg["seed"], stratify=strat)
        train_tf, val_tf = build_image_transforms(data["img_size"])
        train_ds = ImageDataset(tr_df, data["img_dir"], data["filename_col"], target, train_tf)
        val_ds = ImageDataset(va_df, data["img_dir"], data["filename_col"], target, val_tf)
        test_ds = ImageDataset(test, data["img_dir"], data["filename_col"], target, val_tf)
        meta = {"num_classes": int(train[target].nunique())}

    elif task == "timeseries":
        from sklearn.preprocessing import StandardScaler
        from src.datasets import make_windows, SeqDataset

        df = pd.read_csv(data["train_path"])
        sub = pd.read_csv(data["submission_path"]) if Path(data["submission_path"]).exists() else None
        cols = data["feature_cols"] + [data["target_col"]]
        n_val = int(len(df) * cfg["cv"]["val_ratio"])
        split_row = len(df) - n_val
        scaler = StandardScaler().fit(df[cols].iloc[:split_row])  # train 구간만 fit (누수 방지)
        arr = scaler.transform(df[cols])
        X, y = make_windows(arr, data["window"], data["horizon"])
        split = int(len(X) * (1 - cfg["cv"]["val_ratio"]))
        train_ds = SeqDataset(X[:split], y[:split])
        val_ds = SeqDataset(X[split:], y[split:])
        test_ds = val_ds  # 실제 test는 별도 윈도우 생성 필요 (당일 데이터 형식에 맞게)
        meta = {"n_features": len(cols)}
    else:
        raise ValueError(task)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)
    return train_loader, val_loader, test_loader, sub, meta


def run_nn(cfg):
    from src.engine import fit, predict

    train_loader, val_loader, test_loader, sub, meta = _build_nn_loaders(cfg)

    model = build_nn(cfg["model"], cfg["objective"], cfg["hyperparams"], meta)
    metric_fn, minimize = get_torch_metric(cfg["metric"])
    criterion = build_criterion(cfg["objective"], cfg["train"]["loss"])

    # 분류에서 CrossEntropyLoss는 long 타겟 필요 → metric_fn도 long 캐스팅
    if cfg["objective"] == "classification":
        base_metric = metric_fn
        metric_fn = lambda yt, yp: base_metric(yt.long(), yp)

    model, best = fit(
        model, train_loader, val_loader,
        epochs=cfg["train"]["epochs"], lr=cfg["train"]["lr"],
        patience=cfg["train"]["patience"], metric_fn=metric_fn,
        minimize=minimize, criterion=criterion,
    )
    print(f"best val {cfg['metric']}: {best:.4f}")

    preds = predict(model, test_loader)
    if cfg["objective"] == "classification":
        preds = preds.argmax(axis=1)

    if sub is None:
        print("[info] submission_path 없음 → 학습/검증만 수행")
    elif len(preds) != len(sub):
        # 시계열 등에서 test 윈도우 생성이 데이터별로 달라 길이가 안 맞을 때
        print(f"[warn] 예측 길이({len(preds)}) != 제출 행수({len(sub)}) → 제출 저장 생략. "
              f"test 윈도우 생성 로직을 데이터 형식에 맞게 채운 뒤 저장하세요.")
    else:
        sub[cfg["data"]["target_col"]] = preds
        out = cfg["output"]["submission_path"]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out, index=False)
        print(f"saved {out}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML/JSON config 경로")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    print(f"== task={cfg['task']} algo={cfg['algo']} model={cfg['model']} "
          f"objective={cfg['objective']} metric={cfg['metric']} ==")

    if cfg["algo"] == "gbm":
        run_gbm(cfg)
    else:
        run_nn(cfg)


if __name__ == "__main__":
    main()
