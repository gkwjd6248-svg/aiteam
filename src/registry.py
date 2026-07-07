"""알고리즘/모델 이름 → 빌더 매핑.
config의 model 이름만 바꾸면 다른 알고리즘이 학습되도록 하는 중앙 레지스트리.
"""

import torch.nn as nn

from .models import TabularMLP, LSTMRegressor, build_image_model


# ---------- GBM (정형 데이터) ----------
def _normalize_gbm_params(name: str, params: dict) -> dict:
    """트리 개수 키를 라이브러리별 이름으로 통일 (config에선 n_estimators/iterations 아무거나 써도 됨)."""
    params = dict(params)
    n = params.pop("n_estimators", None)
    it = params.pop("iterations", None)
    count = n if n is not None else it  # n_estimators를 표준 키로 우선
    if count is not None:
        if name in ("catboost", "cat"):
            params["iterations"] = count
        else:
            params["n_estimators"] = count
    return params


def build_gbm(name: str, objective: str, params: dict):
    """name: lightgbm|xgboost|catboost, objective: regression|classification."""
    name = name.lower()
    is_reg = objective == "regression"
    params = _normalize_gbm_params(name, params)

    if name in ("lightgbm", "lgb", "lgbm"):
        import lightgbm as lgb
        cls = lgb.LGBMRegressor if is_reg else lgb.LGBMClassifier
        return cls(verbose=-1, **params)

    if name in ("xgboost", "xgb"):
        import xgboost as xgb
        cls = xgb.XGBRegressor if is_reg else xgb.XGBClassifier
        return cls(**params)

    if name in ("catboost", "cat"):
        from catboost import CatBoostRegressor, CatBoostClassifier
        cls = CatBoostRegressor if is_reg else CatBoostClassifier
        params = {"verbose": False, "allow_writing_files": False, **params}
        return cls(**params)

    raise ValueError(f"알 수 없는 GBM 모델: {name}")


GBM_DEFAULTS = {
    "lightgbm": {"n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 31},
    "xgboost": {"n_estimators": 2000, "learning_rate": 0.03, "max_depth": 6,
                "tree_method": "hist"},
    "catboost": {"n_estimators": 2000, "learning_rate": 0.03, "depth": 6},
}


# ---------- 신경망 ----------
def build_nn(name: str, objective: str, params: dict, data_meta: dict):
    """name: mlp|lstm|<timm backbone>. data_meta는 입력 차원 등 데이터에서 추출한 정보."""
    name = name.lower()
    num_classes = params.get("num_classes", 1 if objective == "regression" else data_meta.get("num_classes", 2))

    if name == "mlp":
        return TabularMLP(
            num_dim=data_meta["num_dim"],
            cat_cardinalities=data_meta.get("cat_cardinalities", []),
            emb_dim=params.get("emb_dim", 8),
            hidden=tuple(params.get("hidden", (128, 64))),
            out_dim=num_classes if objective == "classification" else 1,
            dropout=params.get("dropout", 0.2),
        )

    if name == "lstm":
        return LSTMRegressor(
            n_features=data_meta["n_features"],
            hidden=params.get("hidden_size", 64),
            num_layers=params.get("num_layers", 2),
            dropout=params.get("dropout", 0.2),
        )

    # 그 외는 timm backbone 이름으로 간주 (이미지)
    return build_image_model(name, num_classes=num_classes, pretrained=params.get("pretrained", True))


def build_criterion(objective: str, name: str = None):
    if name:
        return {"mse": nn.MSELoss(), "l1": nn.L1Loss(), "mae": nn.L1Loss(),
                "smoothl1": nn.SmoothL1Loss(), "ce": nn.CrossEntropyLoss()}[name.lower()]
    return nn.MSELoss() if objective == "regression" else nn.CrossEntropyLoss()
