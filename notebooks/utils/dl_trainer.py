from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score
# from utils.dl_model import MultiTaskLSTM, MultiTaskGRU, PoseTransformerMTL
def sliding_windows(seq_pos, seq_vel, seq_acc, window_size=300, stride=100):
    """긴 시퀀스를 일정 구간으로 잘라 여러 윈도우 반환"""
    total_len = seq_pos.shape[0]
    windows = []
    for start in range(0, total_len, stride):
        end = start + window_size
        if end > total_len:
            # 부족한 부분은 padding
            pad_len = end - total_len
            pad_pos = torch.zeros((pad_len, *seq_pos.shape[1:]))
            pad_vel = torch.zeros((pad_len, *seq_vel.shape[1:]))
            pad_acc = torch.zeros((pad_len, *seq_acc.shape[1:]))
            seq_p = torch.cat([seq_pos[start:], pad_pos], dim=0)
            seq_v = torch.cat([seq_vel[start:], pad_vel], dim=0)
            seq_a = torch.cat([seq_acc[start:], pad_acc], dim=0)
        else:
            seq_p = seq_pos[start:end]
            seq_v = seq_vel[start:end]
            seq_a = seq_acc[start:end]
        windows.append((seq_p, seq_v, seq_a))
    return windows
# -----------------------------
# ⚙️ Multi-Task 학습 루프
# -----------------------------


import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score
from tqdm import tqdm
import matplotlib.pyplot as plt
from transformers import TimeSeriesTransformerConfig, TimeSeriesTransformerModel


# -----------------------------
# ⚙️ Sliding Window 함수
# -----------------------------
def sliding_windows(seq_pos, seq_vel, seq_acc, window_size=300, stride=100):
    """긴 시퀀스를 일정 구간으로 잘라 여러 윈도우 반환"""
    total_len = seq_pos.shape[0]
    windows = []
    for start in range(0, total_len, stride):
        end = start + window_size
        if end > total_len:
            pad_len = end - total_len
            pad_pos = torch.zeros((pad_len, *seq_pos.shape[1:]))
            pad_vel = torch.zeros((pad_len, *seq_vel.shape[1:]))
            pad_acc = torch.zeros((pad_len, *seq_acc.shape[1:]))
            seq_p = torch.cat([seq_pos[start:], pad_pos], dim=0)
            seq_v = torch.cat([seq_vel[start:], pad_vel], dim=0)
            seq_a = torch.cat([seq_acc[start:], pad_acc], dim=0)
        else:
            seq_p = seq_pos[start:end]
            seq_v = seq_vel[start:end]
            seq_a = seq_acc[start:end]
        windows.append((seq_p, seq_v, seq_a))
    return windows

# -----------------------------
# ⚙️ 학습 루프
# -----------------------------
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score


# -----------------------------
# ⚙️ 학습 함수 (printf 옵션 추가)
# -----------------------------
def train_multitask_transformer(
    train_set, val_set, task_encoder,
    y_mean, y_std,
    n_epochs=100, alpha=1.0, beta=0.1, lr=0.05, batch_size=32,
    device='cuda', printf=True, plot=False
):
    """
    Multi-task Transformer 학습 루프
    - 회귀(UPDRS) + 분류(Task)
    """
    from utils.dl_model import PoseTransformerMTL  # 모델 불러오기

    # 1️⃣ 모델 초기화
    model = PoseTransformerMTL(
        in_dim=225,
        d_model=256,
        nhead=8,
        num_layers=8,
        num_tasks=len(task_encoder.classes_)
    ).to(device)

    # 2️⃣ 옵티마이저 / 손실 정의
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion_reg = nn.MSELoss()
    criterion_cls = nn.CrossEntropyLoss()

    # 3️⃣ DataLoader 정의
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)

    # 4️⃣ 학습 루프
    best_val_loss = float('inf')
    # Loss 및 Metrics 저장용 리스트
    history = {
        'train_loss': [], 'val_loss': [],
        'train_reg': [], 'val_reg': [],
        'train_cls': [], 'val_cls': [],
        'train_mse': [], 'val_mse': [],
        'train_r2': [], 'val_r2': [],
        'train_acc': [], 'val_acc': [],
        'train_f1': [], 'val_f1': [],
    }

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss, total_reg, total_cls = 0, 0, 0

        train_true, train_pred = [], []
        train_task_true, train_task_pred = [], []

        pbar = tqdm(train_loader, desc=f"[Epoch {epoch}/{n_epochs}] Train", leave=False)

        for batch in pbar:
            pos = batch["pos"].to(device).float()  # [B, T, 75, 3]
            label = batch["label"].to(device).float()
            task_id = batch["task_id"].to(device).long()

            y_reg, y_cls = model(pos)

            # Loss 계산
            loss_reg = criterion_reg(y_reg, label)
            loss_cls = criterion_cls(y_cls, task_id)
            loss = alpha * loss_reg + beta * loss_cls

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_reg += loss_reg.item()
            total_cls += loss_cls.item()

            # Metric 계산용 데이터 수집
            train_true.extend(label.detach().cpu().numpy() * y_std + y_mean)
            train_pred.extend(y_reg.detach().cpu().numpy() * y_std + y_mean)
            train_task_true.extend(task_id.detach().cpu().numpy())
            train_task_pred.extend(y_cls.argmax(dim=-1).detach().cpu().numpy())

        scheduler.step()

        # 🔹 Train Metrics
        train_mse = mean_squared_error(train_true, train_pred)
        train_r2 = r2_score(train_true, train_pred)
        train_acc = accuracy_score(train_task_true, train_task_pred)
        train_f1 = f1_score(train_task_true, train_task_pred, average='weighted')

        avg_train_loss = total_loss / len(train_loader)
        avg_train_reg = total_reg / len(train_loader)
        avg_train_cls = total_cls / len(train_loader)

        # 5️⃣ Validation
        model.eval()
        val_true, val_pred = [], []
        val_task_true, val_task_pred = [], []
        val_loss, val_reg, val_cls = 0, 0, 0

        with torch.no_grad():
            for batch in val_loader:
                pos = batch["pos"].to(device).float()
                label = batch["label"].to(device).float()
                task_id = batch["task_id"].to(device).long()

                y_reg, y_cls = model(pos)

                loss_reg = criterion_reg(y_reg, label)
                loss_cls = criterion_cls(y_cls, task_id)
                loss = alpha * loss_reg + beta * loss_cls

                val_loss += loss.item()
                val_reg += loss_reg.item()
                val_cls += loss_cls.item()

                val_true.extend(label.detach().cpu().numpy() * y_std + y_mean)
                val_pred.extend(y_reg.detach().cpu().numpy() * y_std + y_mean)
                val_task_true.extend(task_id.detach().cpu().numpy())
                val_task_pred.extend(y_cls.argmax(dim=-1).detach().cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        avg_val_reg = val_reg / len(val_loader)
        avg_val_cls = val_cls / len(val_loader)

        # 🔹 Validation Metrics
        val_mse = mean_squared_error(val_true, val_pred)
        val_r2 = r2_score(val_true, val_pred)
        val_acc = accuracy_score(val_task_true, val_task_pred)
        val_f1 = f1_score(val_task_true, val_task_pred, average='weighted')

        # 저장
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_reg'].append(avg_train_reg)
        history['val_reg'].append(avg_val_reg)
        history['train_cls'].append(avg_train_cls)
        history['val_cls'].append(avg_val_cls)
        history['train_mse'].append(train_mse)
        history['val_mse'].append(val_mse)
        history['train_r2'].append(train_r2)
        history['val_r2'].append(val_r2)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)

        if printf:
            print(
                f"\n[Epoch {epoch:03d}]"
                f"\nTrainLoss={avg_train_loss:.4f} | ValLoss={avg_val_loss:.4f}"
                f"\n ├─ RegLoss: {avg_train_reg:.4f} / {avg_val_reg:.4f}"
                f"\n ├─ ClsLoss: {avg_train_cls:.4f} / {avg_val_cls:.4f}"
                f"\n ├─ MSE: {train_mse:.4f} / {val_mse:.4f}"
                f"\n ├─ R² : {train_r2:.4f} / {val_r2:.4f}"
                f"\n ├─ ACC: {train_acc:.4f} / {val_acc:.4f}"
                f"\n └─ F1 : {train_f1:.4f} / {val_f1:.4f}"
            )

        # 6️⃣ Best 모델 저장
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_pose_transformer_mtl.pth")

    if printf:
        print(f"\n✅ Training Finished | Best Val Loss: {best_val_loss:.4f}")

    if plot:
        # Loss 및 Metrics 시각화 Plot
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))

        # [0,0] Regression Loss
        axs[0, 0].plot(history['train_reg'], label='Train Reg Loss', marker='o')
        axs[0, 0].plot(history['val_reg'], label='Val Reg Loss', marker='^')
        axs[0, 0].set_title('Regression Loss')
        axs[0, 0].legend()
        axs[0, 0].grid(True)

        # [0,1] Classification Loss
        axs[0, 1].plot(history['train_cls'], label='Train Cls Loss', marker='o')
        axs[0, 1].plot(history['val_cls'], label='Val Cls Loss', marker='^')
        axs[0, 1].set_title('Classification Loss')
        axs[0, 1].legend()
        axs[0, 1].grid(True)

        # [1,0] 0~1 범위의 MSE만 보여주기
        axs[1, 0].plot(history['train_mse'], label='Train MSE', marker='o', color='tab:blue')
        axs[1, 0].plot(history['val_mse'], label='Val MSE', marker='^', color='tab:orange')
        axs[1, 0].set_title('MSE (0~1 범위)')
        axs[1, 0].set_ylim(0, 1)
        axs[1, 0].legend()
        axs[1, 0].grid(True)
        # [1,1] Accuracy
        axs[1, 1].plot(history['train_acc'], label='Train Acc', marker='o', color='tab:blue')
        axs[1, 1].plot(history['val_acc'], label='Val Acc', marker='^', color='tab:orange')
        axs[1, 1].set_title('Accuracy')
        axs[1, 1].legend()
        axs[1, 1].grid(True)

        plt.tight_layout()
        plt.show()
    return model



# -----------------------------
# ⚙️ Sliding Window 평가 (T < window_size 대응)
# -----------------------------
def evaluate_multitask_transformer_sliding(model, dataset, label_encoder, y_mean, y_std,
                                           window_size=500, stride=50, batch_size=1, device="cuda"):
    model.eval()
    all_preds = []

    with torch.no_grad():
        for sample in dataset:
            pos = sample["pos"].to(device).float()
            label = sample["label"].item()

            T = pos.size(0)
            win_preds_reg = []
            win_preds_cls = []

            # (1) 짧은 시퀀스 예외 처리
            if T < window_size:
                window = pos.unsqueeze(0)  # [1, T, 75, 3]
                pred_reg, pred_cls = model(window)
                pred_reg = (pred_reg.cpu().numpy() * y_std) + y_mean # inverse normalization
                win_preds_reg.append(pred_reg.item())
                win_preds_cls.append(pred_cls.argmax(dim=-1).item())
            else:
                # (2) 일반적인 슬라이딩 윈도우
                for start in range(0, T - window_size + 1, stride):
                    window = pos[start:start + window_size].unsqueeze(0)
                    pred_reg, pred_cls = model(window)
                    pred_reg = (pred_reg.cpu().numpy() * y_std) + y_mean # inverse normalization
                    win_preds_reg.append(pred_reg.item())
                    win_preds_cls.append(pred_cls.argmax(dim=-1).item())

            # (3) 안전하게 빈 리스트 방지
            if len(win_preds_reg) == 0:
                continue

            all_preds.append({
                "y_true": label * y_std + y_mean,
                "y_pred": np.mean(win_preds_reg),
                "task_pred": np.bincount(win_preds_cls).argmax()
            })

    print("✅ Sliding Window Evaluation Finished")
    return all_preds


############################ Regressor ############################
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np
class LogCoshLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, pred, target):
        loss = torch.log(torch.cosh(pred - target))
        return loss.mean()

def train_regressor(
    model,
    train_set, val_set,
    n_epochs=100, lr=0.001, batch_size=32,
    device='cuda', printf=True, plot=False
):
    """
    UPDRS (0~4) 회귀 학습 루프
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    criterion = LogCoshLoss()

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)

    best_val_loss = float('inf')
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_r2': [],
        'val_r2': [],
        'train_rmse': [],
        'val_rmse': []
    }

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss, train_true, train_pred = 0, [], []

        for batch in tqdm(train_loader, desc=f"[Epoch {epoch}/{n_epochs}] Train", leave=False):
            pos, vel, acc = batch["pos"].to(device), batch["vel"].to(device), batch["acc"].to(device)
            label = batch["label"].to(device)

            pred = model(pos, vel, acc)
            loss = criterion(pred, label)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

            train_true.extend(label.cpu().numpy())
            train_pred.extend(pred.detach().cpu().numpy())

        scheduler.step()
        avg_train_loss = total_loss / len(train_loader)
        train_r2 = r2_score(train_true, train_pred)
        train_rmse = mean_squared_error(train_true, train_pred)

        # Validation
        model.eval()
        val_loss, val_true, val_pred = 0, [], []
        with torch.no_grad():
            for batch in val_loader:
                pos, vel, acc = batch["pos"].to(device), batch["vel"].to(device), batch["acc"].to(device)
                label = batch["label"].to(device)
                pred = model(pos, vel, acc)
                loss = criterion(pred, label)
                val_loss += loss.item()
                val_true.extend(label.cpu().numpy())
                val_pred.extend(pred.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_r2 = r2_score(val_true, val_pred)
        val_rmse = mean_squared_error(val_true, val_pred)

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_r2'].append(train_r2)
        history['val_r2'].append(val_r2)
        history['train_rmse'].append(train_rmse)
        history['val_rmse'].append(val_rmse)

        if printf:
            print(
                f"\n[Epoch {epoch:03d}] "
                f"Train RMSE={train_rmse:.4f} | Val RMSE={val_rmse:.4f}"
                f"\n └─ (R²: {train_r2:.4f} / {val_r2:.4f})"
            )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_joint_transformer_regressor.pth")

    if printf:
        print(f"\n✅ Training Finished | Best Val Loss: {best_val_loss:.4f}")

    if plot:
        plt.figure(figsize=(10, 8))
        # 3x1 subplot: loss, rmse, r2

        # 1. Loss
        plt.subplot(3, 1, 1)
        plt.plot(history['train_loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Val Loss')
        plt.title("Loss")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # 2. RMSE
        plt.subplot(3, 1, 2)
        plt.plot(history['train_rmse'], label=f'Train (R²={history["train_r2"][-1]:.3f})')
        plt.plot(history['val_rmse'], label=f'Val (R²={history["val_r2"][-1]:.3f})')
        plt.title("RMSE")
        plt.xlabel('Epoch')
        plt.ylabel('RMSE')
        plt.legend()
        plt.grid(True)

        # 3. R2
        plt.subplot(3, 1, 3)
        plt.plot(history['train_r2'], label='Train R²')
        plt.plot(history['val_r2'], label='Val R²')
        plt.title("R² Score")
        plt.xlabel('Epoch')
        plt.ylabel('R²')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    return model


def evaluate_regressor_sliding(model, dataset, window_size=500, stride=50, device="cuda"):
    model.eval()
    all_preds = []

    with torch.no_grad():
        for sample in dataset:
            pos = sample["pos"].to(device).float()
            vel = sample["vel"].to(device).float()
            acc = sample["acc"].to(device).float()
            label = sample["label"].item()
            T = pos.size(0)
            win_preds = []

            if T < window_size:
                pred = model(pos.unsqueeze(0), vel.unsqueeze(0), acc.unsqueeze(0))
                win_preds.append(pred.item())
            else:
                for start in range(0, T - window_size + 1, stride):
                    pred = model(
                        pos[start:start + window_size].unsqueeze(0),
                        vel[start:start + window_size].unsqueeze(0),
                        acc[start:start + window_size].unsqueeze(0),
                    )
                    win_preds.append(pred.item())

            all_preds.append({
                "y_true": label,
                "y_pred": np.mean(win_preds),
            })

    print("✅ Sliding Window Evaluation Finished")
    return all_preds


def train_classifier(
    model,
    train_set, val_set,
    n_epochs=100, lr=0.001, batch_size=32,
    device='cuda', printf=True, plot=False
):
    """
    UPDRS (0~4) 분류 학습 루프 + Confusion Matrix 시각화 추가
    F1 Score 시각화도 포함
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    criterion = torch.nn.CrossEntropyLoss()

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=4)

    best_val_acc = 0.0
    best_epoch_val_true = []
    best_epoch_val_pred = []
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
        'train_f1': [],
        'val_f1': [],
    }

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss, train_true, train_pred = 0, [], []

        for batch in tqdm(train_loader, desc=f"[Epoch {epoch}/{n_epochs}] Train", leave=False):
            pos, vel, acc = batch["pos"].to(device), batch["vel"].to(device), batch["acc"].to(device)
            label = batch["label"].to(device)

            logits = model(pos, vel, acc)
            loss = criterion(logits, label)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

            pred_cls = logits.argmax(dim=1)
            train_true.extend(label.cpu().numpy())
            train_pred.extend(pred_cls.cpu().numpy())

        scheduler.step()
        avg_train_loss = total_loss / len(train_loader)
        train_acc = (np.array(train_true) == np.array(train_pred)).mean()
        # F1 Score 측정 (macro 평균)
        train_f1 = f1_score(train_true, train_pred, average='macro')

        # Validation
        model.eval()
        val_loss, val_true, val_pred = 0, [], []
        with torch.no_grad():
            for batch in val_loader:
                pos, vel, acc = batch["pos"].to(device), batch["vel"].to(device), batch["acc"].to(device)
                label = batch["label"].to(device)
                logits = model(pos, vel, acc)
                loss = criterion(logits, label)
                val_loss += loss.item()
                pred_cls = logits.argmax(dim=1)
                val_true.extend(label.cpu().numpy())
                val_pred.extend(pred_cls.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_acc = (np.array(val_true) == np.array(val_pred)).mean()
        val_f1 = f1_score(val_true, val_pred, average='macro')

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)

        if printf:
            print(
                f"\n[Epoch {epoch:03d}] "
                f"Train Acc={train_acc:.4f} | Val Acc={val_acc:.4f} | "
                f"Train F1={train_f1:.4f} | Val F1={val_f1:.4f}"
            )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_joint_transformer_classifier.pth")
            # confusion matrix 값 저장 (최고 validation acc시)
            best_epoch_val_true = np.array(val_true)
            best_epoch_val_pred = np.array(val_pred)

    if printf:
        print(f"\n✅ Training Finished | Best Val Accuracy: {best_val_acc:.4f}")

    if plot:
        plt.figure(figsize=(12, 8))
        # 3x1 subplot: loss, acc, f1

        # 1. Loss
        plt.subplot(3, 1, 1)
        plt.plot(history['train_loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Val Loss')
        plt.title("Loss")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # 2. Accuracy
        plt.subplot(3, 1, 2)
        plt.plot(history['train_acc'], label=f'Train Acc={history["train_acc"][-1]:.3f}')
        plt.plot(history['val_acc'], label=f'Val Acc={history["val_acc"][-1]:.3f}')
        plt.title("Accuracy")
        plt.xlabel('Epoch')
        plt.ylabel('Acc')
        plt.legend()
        plt.grid(True)

        # 3. F1 Score
        plt.subplot(3, 1, 3)
        plt.plot(history['train_f1'], label=f'Train F1={history["train_f1"][-1]:.3f}')
        plt.plot(history['val_f1'], label=f'Val F1={history["val_f1"][-1]:.3f}')
        plt.title("F1 Score (macro)")
        plt.xlabel('Epoch')
        plt.ylabel('F1 Score')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()

        # Confusion matrix plot (최고 validation acc에서의 confusion matrix)
        if len(best_epoch_val_true) > 0 and len(best_epoch_val_pred) > 0:
            cm = confusion_matrix(best_epoch_val_true, best_epoch_val_pred)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            plt.figure(figsize=(6, 5))
            disp.plot(cmap='Blues', values_format="d")
            plt.title('Best Epoch Validation Confusion Matrix')
            plt.show()

    return model
