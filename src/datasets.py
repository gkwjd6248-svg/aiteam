import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import torchvision.transforms as T
    from PIL import Image
except ImportError:
    T = None
    Image = None


class TabularDataset(Dataset):
    """수치형 + 범주형 정형 데이터. __getitem__은 (x, y)를 반환하며
    x는 cat_cols가 있으면 (num, cat) 튜플, 없으면 num 텐서 그대로."""

    def __init__(self, df, num_cols, cat_cols=None, target_col=None):
        self.num = torch.tensor(df[num_cols].values, dtype=torch.float32)
        self.cat = (
            torch.tensor(df[cat_cols].values, dtype=torch.long)
            if cat_cols
            else None
        )
        if target_col is not None:
            self.y = torch.tensor(df[target_col].values, dtype=torch.float32)
        else:
            self.y = torch.zeros(len(df))  # 추론용 더미 타겟

    def __len__(self):
        return len(self.num)

    def __getitem__(self, idx):
        x = (self.num[idx], self.cat[idx]) if self.cat is not None else self.num[idx]
        return x, self.y[idx]


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_image_transforms(img_size: int = 224):
    train_tf = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    val_tf = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, val_tf


class ImageDataset(Dataset):
    """이미지 분류/회귀 데이터. df[filename_col]에 파일명, df[label_col]에 타겟."""

    def __init__(self, df, img_dir, filename_col, label_col, transform):
        self.paths = df[filename_col].values
        self.labels = df[label_col].values if label_col in df.columns else None
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(f"{self.img_dir}/{self.paths[idx]}").convert("RGB")
        img = self.transform(img)
        y = float(self.labels[idx]) if self.labels is not None else 0.0
        return img, torch.tensor(y)


def make_windows(arr: np.ndarray, window: int, horizon: int = 1):
    """시계열 슬라이딩 윈도우 생성. arr: (T, F), 마지막 컬럼을 타겟으로 가정.
    반환: X (N, window, F), y (N,)"""
    X, y = [], []
    for i in range(len(arr) - window - horizon + 1):
        X.append(arr[i : i + window])
        y.append(arr[i + window + horizon - 1, -1])
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")


class SeqDataset(Dataset):
    """시계열 시퀀스 데이터. X: (N, window, F), y: (N,)"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
