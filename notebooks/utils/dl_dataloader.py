import os, json, numpy as np
from glob import glob
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, Subset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# ------------------------------------------------------------
# 🔹 Base Dataset (Validation용)
# ------------------------------------------------------------
class PoseHandSequenceDataset(Dataset):
    """
    Mediapipe JSON 시퀀스를 (T, 75, 3) 형태로 읽어옴.
    Pose(33) + LeftHand(21) + RightHand(21) = 75 joints
    """

    def __init__(self, data_root, label_dict, label_encoder=None,
                 max_len=300, normalize=False, include_vel_acc=True, label_norm=False):
        self.samples = []
        self.max_len = max_len
        self.normalize = normalize
        self.include_vel_acc = include_vel_acc
        self.label_norm = label_norm
        self.data_root = data_root

        for subj, subj_data in tqdm(label_dict.items(), desc="Loading subjects"):
            for task_name, task_info in subj_data.items():
                for cam, info in task_info.items():
                    avg = info["avg"]  # 0~4 UPDRS label
                    updrs_major = info["majority"]  # 0~4 UPDRS major label
                    task_dir = os.path.join(data_root, subj, task_name)
                    if not os.path.exists(task_dir):
                        continue

                    json_files = sorted(glob(os.path.join(task_dir, "*.json")))
                    if len(json_files) == 0:
                        continue

                    seq_tuple = self._load_sequence(json_files)
                    if seq_tuple is None:
                        continue

                    seq_pos, seq_vel, seq_acc = seq_tuple
                    self.samples.append((seq_pos, seq_vel, seq_acc, avg, updrs_major, task_name))

        labels = [s[3] for s in self.samples]
        self.y_mean, self.y_std = np.mean(labels), np.std(labels)
        print(f"✅ Loaded {len(self.samples)} sequences | Label mean={self.y_mean:.3f}, std={self.y_std:.3f}")

        # Label Encoder
        if label_encoder is not None:
            self.task_encoder = label_encoder
        else:
            self.task_encoder = LabelEncoder()
            self.task_encoder.fit([s[-1] for s in self.samples])

    def _load_sequence(self, json_files):
        NUM_POSE, NUM_HAND = 33, 21
        TOTAL_JOINTS = NUM_POSE + 2 * NUM_HAND  # 75
        all_frames = []

        for jf in json_files:
            with open(jf, 'r') as f:
                data = json.load(f)

            frame = []
            for key, num in [
                ("pose_landmarks", NUM_POSE),
                ("left_hand_landmarks", NUM_HAND),
                ("right_hand_landmarks", NUM_HAND)
            ]:
                lm_list = data.get(key) or []
                if isinstance(lm_list, list) and len(lm_list) > 0:
                    for lm in lm_list:
                        frame.extend([
                            lm.get("x", 0.0),
                            lm.get("y", 0.0),
                            lm.get("z", 0.0)
                        ])
                else:
                    frame.extend([0.0] * num * 3)

            frame = frame[:TOTAL_JOINTS * 3] + [0.0] * max(0, TOTAL_JOINTS * 3 - len(frame))
            all_frames.append(frame)

        if len(all_frames) == 0:
            return None

        seq = np.array(all_frames, dtype=np.float32).reshape(-1, TOTAL_JOINTS, 3)

        # Length normalization
        if seq.shape[0] > self.max_len:
            seq = seq[:self.max_len]
        elif seq.shape[0] < self.max_len:
            pad = np.zeros((self.max_len - seq.shape[0], TOTAL_JOINTS, 3), dtype=np.float32)
            seq = np.concatenate([seq, pad], axis=0)

        # Spatial normalization
        if self.normalize:
            seq = (seq - np.mean(seq, axis=(0, 1), keepdims=True)) / (np.std(seq, axis=(0, 1), keepdims=True) + 1e-6)

        # Velocity & Acceleration
        if self.include_vel_acc:
            vel = np.diff(seq, axis=0, prepend=seq[0:1])
            acc = np.diff(vel, axis=0, prepend=vel[0:1])
        else:
            vel = np.zeros_like(seq)
            acc = np.zeros_like(seq)

        return seq, vel, acc

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq_pos, seq_vel, seq_acc, updrs, updrs_major, task = self.samples[idx]
        seq_pos = torch.tensor(seq_pos, dtype=torch.float32)
        seq_vel = torch.tensor(seq_vel, dtype=torch.float32)
        seq_acc = torch.tensor(seq_acc, dtype=torch.float32)

        # 🔹 정규화 X (UPDRS는 이미 0~4)
        label = torch.tensor(updrs_major, dtype=torch.long)
        task_id = torch.tensor(self.task_encoder.transform([task])[0], dtype=torch.long)

        return {
            "pos": seq_pos,
            "vel": seq_vel,
            "acc": seq_acc,
            "label": label,
            "task_id": task_id,
            "task_name": task
        }


# ------------------------------------------------------------
# 🔹 Train Dataset: 랜덤 윈도우 샘플링 버전
# ------------------------------------------------------------
class PoseHandTrainDataset(PoseHandSequenceDataset):
    def __getitem__(self, idx):
        seq_pos, seq_vel, seq_acc, updrs, updrs_major, task = self.samples[idx]
        T = seq_pos.shape[0]
        window_size = self.max_len

        if T > window_size:
            start = np.random.randint(0, T - window_size + 1)
            seq_pos = seq_pos[start:start + window_size]
            seq_vel = seq_vel[start:start + window_size]
            seq_acc = seq_acc[start:start + window_size]
        else:
            pad = np.zeros((window_size - T, 75, 3))
            seq_pos = np.concatenate([seq_pos, pad], axis=0)
            seq_vel = np.concatenate([seq_vel, pad], axis=0)
            seq_acc = np.concatenate([seq_acc, pad], axis=0)

        seq_pos = torch.tensor(seq_pos, dtype=torch.float32)
        seq_vel = torch.tensor(seq_vel, dtype=torch.float32)
        seq_acc = torch.tensor(seq_acc, dtype=torch.float32)
        label = torch.tensor(updrs_major, dtype=torch.long)
        task_id = torch.tensor(self.task_encoder.transform([task])[0], dtype=torch.long)

        return {
            "pos": seq_pos,
            "vel": seq_vel,
            "acc": seq_acc,
            "label": label,
            "task_id": task_id,
            "task_name": task
        }


# ------------------------------------------------------------
# 🔹 Split helper
# ------------------------------------------------------------
def split_dataset(dataset, test_size=0.2, seed=42):
    indices = np.arange(len(dataset))
    train_idx, val_idx = train_test_split(indices, test_size=test_size, random_state=seed)
    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)
    print(f"Train: {len(train_set)} samples | Validation: {len(val_set)} samples")
    return train_set, val_set


# ------------------------------------------------------------
# 🔹 통합 생성 함수
# ------------------------------------------------------------
import copy

def get_train_val_datasets_with_windowing(
    data_root, label_json_path, max_len=300, normalize=False,
    test_size=0.2, include_vel_acc=True
):
    label_dict = json.load(open(label_json_path))
    base_dataset = PoseHandSequenceDataset(
        data_root, label_dict,
        max_len=max_len,
        normalize=normalize,
        include_vel_acc=include_vel_acc,
        label_norm=False
    )
    task_encoder = base_dataset.task_encoder

    # Split
    train_subset, val_subset = split_dataset(base_dataset, test_size=test_size)

    # ✅ train dataset
    train_dataset = PoseHandTrainDataset(
        data_root, label_dict,
        label_encoder=task_encoder,
        max_len=max_len,
        normalize=normalize,
        include_vel_acc=include_vel_acc,
        label_norm=False
    )
    train_dataset.samples = [base_dataset.samples[i] for i in train_subset.indices]

    # ✅ val dataset (copy!)
    val_dataset = copy.deepcopy(base_dataset)
    val_dataset.samples = [base_dataset.samples[i] for i in val_subset.indices]

    # ✅ label scale 통일
    val_dataset.y_mean = train_dataset.y_mean
    val_dataset.y_std = train_dataset.y_std

    return train_dataset, val_dataset, task_encoder