"""config 로더. YAML/JSON 파일을 읽어 기본값과 병합하고 최소 검증을 수행한다.
스크립트는 이 config 하나만 보면 되도록 모든 실행 파라미터를 담는다.
"""

import json
from pathlib import Path

import yaml

DEFAULTS = {
    "task": "tabular",          # tabular | image | timeseries
    "algo": "gbm",              # gbm | nn
    "model": "lightgbm",        # gbm: lightgbm|xgboost|catboost|all ; nn: mlp|lstm|<timm backbone>
    "objective": "regression",  # regression | classification
    "metric": "rmse",           # rmse|mae|macro_f1|accuracy|auc
    "seed": 42,
    "data": {
        "train_path": "data/train.csv",
        "test_path": "data/test.csv",
        "submission_path": "data/sample_submission.csv",
        "target_col": "target",
        # tabular
        "num_cols": [],         # 비우면 target/cat 제외 전체 자동
        "cat_cols": [],
        # image
        "img_dir": "data/images",
        "filename_col": "filename",
        "img_size": 224,
        # timeseries
        "feature_cols": [],
        "window": 14,
        "horizon": 1,
    },
    "cv": {
        "scheme": "kfold",      # kfold | group | time (timeseries는 자동 time)
        "n_splits": 5,          # gbm
        "val_ratio": 0.2,       # nn / timeseries
        "group_col": None,      # scheme=group일 때 사용
    },
    "hyperparams": {},          # 모델 빌더로 그대로 전달 (freeform)
    "train": {                  # nn 학습 루프용
        "batch_size": 512,
        "lr": 1e-3,
        "epochs": 100,
        "patience": 8,
        "loss": None,           # None이면 objective로 자동
        "num_workers": 0,
    },
    "output": {
        "submission_path": "submissions/submission.csv",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str) -> dict:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        raw = yaml.safe_load(text)
    elif p.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raise ValueError(f"지원하지 않는 config 형식: {p.suffix}")
    cfg = _deep_merge(DEFAULTS, raw or {})
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    assert cfg["task"] in ("tabular", "image", "timeseries"), cfg["task"]
    assert cfg["algo"] in ("gbm", "nn"), cfg["algo"]
    assert cfg["objective"] in ("regression", "classification"), cfg["objective"]
    if cfg["algo"] == "gbm" and cfg["task"] != "tabular":
        raise ValueError("gbm 알고리즘은 tabular 태스크에서만 지원됩니다.")
    if cfg["task"] == "image" and cfg["algo"] != "nn":
        raise ValueError("image 태스크는 nn 알고리즘을 사용하세요.")
