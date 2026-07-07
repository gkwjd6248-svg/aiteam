import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, mean_squared_error, mean_absolute_error


# ---------- torch (신경망 검증 루프용, 입력은 텐서) ----------
def rmse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    return torch.sqrt(torch.mean((y_true - y_pred) ** 2)).item()


def mae(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    return torch.mean(torch.abs(y_true - y_pred)).item()


def macro_f1(y_true: torch.Tensor, y_logits: torch.Tensor) -> float:
    pred_cls = y_logits.argmax(dim=1).numpy()
    return f1_score(y_true.numpy(), pred_cls, average="macro")


def accuracy(y_true: torch.Tensor, y_logits: torch.Tensor) -> float:
    pred_cls = y_logits.argmax(dim=1).numpy()
    return accuracy_score(y_true.numpy(), pred_cls)


def auc(y_true: torch.Tensor, y_prob: torch.Tensor) -> float:
    return roc_auc_score(y_true.numpy(), y_prob.numpy())


# 지표 이름 → (함수, minimize 여부). 신경망 fit()에 넘길 때 사용.
TORCH_METRICS = {
    "rmse": (rmse, True),
    "mae": (mae, True),
    "macro_f1": (macro_f1, False),
    "accuracy": (accuracy, False),
    "auc": (auc, False),
}


def get_torch_metric(name: str):
    """returns (metric_fn, minimize)"""
    return TORCH_METRICS[name.lower()]


# ---------- sklearn (GBM 경로용, 입력은 numpy array) ----------
def sklearn_metric(name: str, y_true, y_pred):
    """y_pred: 회귀는 예측값, 분류(f1/accuracy)는 클래스 라벨, auc는 확률."""
    name = name.lower()
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if name == "rmse":
        return mean_squared_error(y_true, y_pred) ** 0.5
    if name == "mae":
        return mean_absolute_error(y_true, y_pred)
    if name == "macro_f1":
        return f1_score(y_true, y_pred, average="macro")
    if name == "accuracy":
        return accuracy_score(y_true, y_pred)
    if name == "auc":
        return roc_auc_score(y_true, y_pred)
    raise ValueError(f"알 수 없는 지표: {name}")


MINIMIZE = {"rmse": True, "mae": True, "macro_f1": False, "accuracy": False, "auc": False}
