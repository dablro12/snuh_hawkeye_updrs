import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score
from tqdm import tqdm
import matplotlib.pyplot as plt

# -----------------------------
# ⚙️ LSTM Model (동일)
# -----------------------------
class MultiTaskLSTM(nn.Module):
    def __init__(self, input_dim=675, hidden_dim=256, num_layers=2, num_tasks=10, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout, bidirectional=True
        )
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        # Heads
        self.reg_head = nn.Linear(256, 1)        # UPDRS 회귀
        self.cls_head = nn.Linear(256, num_tasks)  # Task 분류

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]           # 마지막 타임스텝
        shared = self.shared(out)
        updrs = self.reg_head(shared).squeeze(-1)
        task_logits = self.cls_head(shared)
        return updrs, task_logits
    

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score
from tqdm import tqdm
import matplotlib.pyplot as plt

# -----------------------------
# ⚙️ MultiTask GRU
# -----------------------------
class MultiTaskGRU(nn.Module):
    def __init__(self, input_dim=675, hidden_dim=128, num_layers=1, num_tasks=10, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=num_layers,
                          batch_first=True, bidirectional=True)
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # Heads
        self.reg_head = nn.Linear(128, 1)         # UPDRS 회귀
        self.cls_head = nn.Linear(128, num_tasks) # Task 분류

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]  # 마지막 타임스텝
        shared = self.shared(out)
        updrs = self.reg_head(shared).squeeze(-1)
        task_logits = self.cls_head(shared)
        return updrs, task_logits

import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class PoseEmbedding(nn.Module):
    """Embedding Projection"""
    def __init__(self, in_dim=225, d_model=256, max_len=300):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model))

    def forward(self, x):
        # x: [B, T, in_dim]
        x = self.proj(x) + self.pos_encoding[:, :x.size(1)]
        return x


class PoseTransformerBackbone(nn.Module):
    """Transformer Backbone"""
    def __init__(self, d_model=256, nhead=8, num_layers=4):
        super().__init__()
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        return self.encoder(x)  # [B, T, D]
    
class MultiTaskHeads(nn.Module):
    """Multi Task Head""" 
    def __init__(self, d_model=256, num_tasks=8):
        super().__init__()
        self.updrs_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1)
        )
        self.task_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_tasks)
        )

    def forward(self, x):
        # temporal average pooling
        pooled = x.mean(dim=1)
        return self.updrs_head(pooled).squeeze(-1), self.task_head(pooled)

class ClassificationHead(nn.Module):
    """Classification Head only"""
    def __init__(self, d_model=256, num_tasks=8):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_tasks)
        )

    def forward(self, x):
        # temporal average pooling
        pooled = x.mean(dim=1)
        return self.head(pooled)

class RegressionHead(nn.Module):
    """Regression Head only"""
    def __init__(self, d_model=256):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1)
        )

    def forward(self, x):
        # temporal average pooling
        pooled = x.mean(dim=1)
        return self.head(pooled).squeeze(-1)

class PoseTransformer(nn.Module):
    """
    MTL : Multi-Task Learning
    """
    def __init__(self, in_dim=225, d_model=256, nhead=8, num_layers=4, num_tasks=8, task_mode = "MTL"):
        super().__init__()
        self.task_mode = task_mode
        self.embedding = PoseEmbedding(in_dim, d_model)
        self.backbone = PoseTransformerBackbone(d_model, nhead, num_layers)
        
        if task_mode == "MTL":
            self.heads = MultiTaskHeads(d_model, num_tasks)
        elif task_mode == "CLS":
            self.heads = ClassificationHead(d_model, num_tasks)
        elif task_mode == "REG":
            self.heads = RegressionHead(d_model)

    def forward(self, pos):
        # pos: [B, T, 75, 3]
        x = pos.view(pos.size(0), pos.size(1), -1)  # [B, T, 225]
        x = self.embedding(x)
        x = self.backbone(x)
        if self.task_mode == "MTL":
            y_reg, y_cls = self.heads(x)
            return y_reg, y_cls
        elif self.task_mode == "CLS":
            y_cls = self.heads(x)
            return y_cls
        elif self.task_mode == "REG":
            y_reg = self.heads(x)
            return y_reg
        return y_reg, y_cls


import torch
import torch.nn as nn

import torch
import torch.nn as nn
import torch.nn.functional as F


class JointTransformerRegressor(nn.Module):
    """
    🧠 JointTransformerRegressor (Bounded Regression ver.)
    - (x,y,z,vx,vy,vz,ax,ay,az) 9D joint 입력
    - CLS token 기반 sequence-level regression
    - Sigmoid × 4 bounded output (0~4)
    """

    def __init__(self, num_joints=75, joint_dim=9, joint_embed_dim=32,
                 d_model=256, nhead=8, num_layers=4, dropout=0.1, max_len=500):
        super().__init__()

        # 1️⃣ Joint-level embedding
        self.joint_embed = nn.Linear(joint_dim, joint_embed_dim)
        self.frame_embed = nn.Linear(num_joints * joint_embed_dim, d_model)

        # 2️⃣ Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len + 1, d_model))

        # 3️⃣ CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # 4️⃣ Transformer backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 5️⃣ Regression head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.joint_embed.weight)
        nn.init.xavier_uniform_(self.frame_embed.weight)
        nn.init.normal_(self.pos_encoding, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, pos, vel=None, acc=None):
        """
        pos, vel, acc: [B, T, J, 3]
        """
        if vel is not None and acc is not None:
            pos = torch.cat([pos, vel, acc], dim=-1)  # [B, T, J, 9]
        B, T, J, D = pos.shape

        x = self.joint_embed(pos)
        x = x.flatten(2)
        x = self.frame_embed(x)

        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_encoding[:, :x.size(1)]
        x = self.transformer(x)

        cls_out = x[:, 0, :]
        raw_y = self.head(cls_out).squeeze(-1)

        # (0~4) bounded sigmoid scaling
        y = torch.sigmoid(raw_y) * 4.0
        return y

class JointTransformerClassifier(nn.Module):
    """
    🧠 JointTransformerClassifier
    - (x,y,z,vx,vy,vz,ax,ay,az) 9D joint 입력
    - CLS token 기반 sequence-level classification
    - Classification over UPDRS class (e.g. 0~4)
    """

    def __init__(self, num_joints=75, joint_dim=9, joint_embed_dim=32,
                    d_model=256, nhead=8, num_layers=4, dropout=0.1, max_len=500, num_classes=5):
        super().__init__()

        # 1️⃣ Joint-level embedding
        self.joint_embed = nn.Linear(joint_dim, joint_embed_dim)
        self.frame_embed = nn.Linear(num_joints * joint_embed_dim, d_model)

        # 2️⃣ Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len + 1, d_model))

        # 3️⃣ CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # 4️⃣ Transformer backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 5️⃣ Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.joint_embed.weight)
        nn.init.xavier_uniform_(self.frame_embed.weight)
        nn.init.normal_(self.pos_encoding, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, pos, vel=None, acc=None):
        """
        pos, vel, acc: [B, T, J, 3]
        """
        if vel is not None and acc is not None:
            pos = torch.cat([pos, vel, acc], dim=-1)  # [B, T, J, 9]
        B, T, J, D = pos.shape

        x = self.joint_embed(pos)
        x = x.flatten(2)
        x = self.frame_embed(x)

        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.pos_encoding[:, :x.size(1)]
        x = self.transformer(x)

        cls_out = x[:, 0, :]
        logits = self.head(cls_out)
        return logits
