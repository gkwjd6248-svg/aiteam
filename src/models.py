import torch
import torch.nn as nn


class TabularMLP(nn.Module):
    """수치형 + 범주형(임베딩) 정형 데이터용 MLP."""

    def __init__(
        self,
        num_dim: int,
        cat_cardinalities=None,
        emb_dim: int = 8,
        hidden=(128, 64),
        out_dim: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        cat_cardinalities = cat_cardinalities or []
        self.embeddings = nn.ModuleList(
            [nn.Embedding(card, emb_dim) for card in cat_cardinalities]
        )
        in_dim = num_dim + emb_dim * len(cat_cardinalities)
        layers = []
        for h in hidden:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, num, cat=None):
        x = num
        if cat is not None and len(self.embeddings) > 0:
            emb = [e(cat[:, i]) for i, e in enumerate(self.embeddings)]
            x = torch.cat([num] + emb, dim=1)
        return self.mlp(x).squeeze(-1)


class LSTMRegressor(nn.Module):
    """시계열 회귀용 LSTM. 입력 (B, window, n_features) -> 마지막 타임스텝 사용."""

    def __init__(self, n_features: int, hidden: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def build_image_model(backbone: str = "efficientnet_b0", num_classes: int = 1, pretrained: bool = True):
    """timm pretrained backbone. num_classes=1이면 회귀용(squeeze 필요)."""
    import timm

    model = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)
    if num_classes == 1:
        base = model

        class _Regressor(nn.Module):
            def __init__(self, base):
                super().__init__()
                self.base = base

            def forward(self, x):
                return self.base(x).squeeze(-1)

        return _Regressor(base)
    return model
