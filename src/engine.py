import torch
import torch.nn as nn

from .utils import get_device

DEVICE = get_device()


def _move(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    return tuple(t.to(device) for t in x)


def _forward(model, x):
    return model(x) if torch.is_tensor(x) else model(*x)


def run_epoch(model, loader, criterion, optimizer=None, scaler=None, device=DEVICE):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(is_train):
        need_long = isinstance(criterion, nn.CrossEntropyLoss)
        for x, y in loader:
            x = _move(x, device)
            y = y.to(device)
            if need_long:
                y = y.long()  # 분류 손실(CrossEntropy)은 정수 타겟 필요

            with torch.amp.autocast(device.type, enabled=torch.cuda.is_available()):
                pred = _forward(model, x)
                loss = criterion(pred, y)

            if is_train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * y.size(0)
            preds.append(pred.detach().cpu())
            targets.append(y.detach().cpu())

    preds = torch.cat(preds)
    targets = torch.cat(targets)
    return total_loss / len(targets), preds, targets


def fit(
    model,
    train_loader,
    val_loader,
    epochs: int = 50,
    lr: float = 1e-3,
    patience: int = 6,
    metric_fn=None,
    minimize: bool = True,
    criterion=None,
    device=DEVICE,
):
    criterion = criterion or nn.MSELoss()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min" if minimize else "max", patience=2, factor=0.5
    )
    scaler = torch.amp.GradScaler(device.type, enabled=torch.cuda.is_available())

    best_score = float("inf") if minimize else -float("inf")
    best_state, no_improve = None, 0

    for epoch in range(epochs):
        train_loss, _, _ = run_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_preds, val_targets = run_epoch(model, val_loader, criterion, device=device)
        score = metric_fn(val_targets, val_preds) if metric_fn else val_loss
        scheduler.step(score)

        improved = score < best_score if minimize else score > best_score
        if improved:
            best_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        print(
            f"[{epoch:03d}] train_loss={train_loss:.4f} "
            f"val_score={score:.4f} best={best_score:.4f}"
        )

        if no_improve >= patience:
            print("early stopping")
            break

    model.load_state_dict(best_state)
    return model, best_score


def predict(model, loader, device=DEVICE):
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            x = _move(x, device)
            pred = _forward(model, x)
            preds.append(pred.cpu())
    return torch.cat(preds).numpy()
