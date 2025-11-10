import os, json, numpy as np
from glob import glob
from tqdm import tqdm 
# -------------------------------
# 🧩 기본 Feature 추출 함수
# -------------------------------
def extract_task_statistical_feature(task_dir):
    """
    원래의 프레임 단위 좌표 데이터는 시간에 따라 매우 길고 불균일하기 때문에,
    이걸 머신러닝(ML) 모델이 다루기 쉽게 “숫자 한 줄”로 바꾸는 게 목적
    """ 
    json_files = sorted(glob(os.path.join(task_dir, "*.json")))
    if len(json_files) == 0:
        return None

    NUM_POSE, NUM_HAND = 33, 21
    FIXED_LEN = (NUM_POSE + 2*NUM_HAND) * 3

    all_frames = []
    for jf in json_files:
        with open(jf, 'r') as f:
            data = json.load(f)

        frame = []
        for key, num in [("pose_landmarks", NUM_POSE),
                         ("left_hand_landmarks", NUM_HAND),
                         ("right_hand_landmarks", NUM_HAND)]:
            lm_list = data.get(key, [])
            if lm_list:
                for lm in lm_list:
                    frame.extend([lm.get("x", 0.0), lm.get("y", 0.0), lm.get("z", 0.0)])
            else:
                frame.extend([0.0] * num * 3)

        frame = frame[:FIXED_LEN] + [0.0] * max(0, FIXED_LEN - len(frame))
        all_frames.append(frame)

    all_frames = np.array(all_frames)

    # 기본 좌표
    feat_pos = np.concatenate([
        np.mean(all_frames, axis=0),
        np.std(all_frames, axis=0),
        np.min(all_frames, axis=0),
        np.max(all_frames, axis=0)
    ])

    # 속도, 가속도 계산
    diff1 = np.diff(all_frames, axis=0)          # 1차 차분 (velocity)
    diff2 = np.diff(all_frames, n=2, axis=0)     # 2차 차분 (acceleration)

    feat_vel = np.concatenate([
        np.mean(diff1, axis=0),
        np.std(diff1, axis=0),
        np.min(diff1, axis=0),
        np.max(diff1, axis=0)
    ]) if len(diff1) > 0 else np.zeros_like(feat_pos)

    feat_acc = np.concatenate([
        np.mean(diff2, axis=0),
        np.std(diff2, axis=0),
        np.min(diff2, axis=0),
        np.max(diff2, axis=0)
    ]) if len(diff2) > 0 else np.zeros_like(feat_pos)

    return feat_pos, feat_vel, feat_acc


import os, json, numpy as np
from glob import glob

def extract_task_flatten_feature(task_dir, num_pose=33, num_hand=21, max_frames=100):
    """
    각 프레임의 joint(x,y,z) 좌표를 flatten하여 반환하고,
    1차/2차 차분(velocity, acceleration)도 각각 flatten으로 계산합니다.

    Returns:
        feat_pos (np.ndarray): (max_frames * total_joints * 3,)
        feat_vel (np.ndarray): ((max_frames-1) * total_joints * 3,)
        feat_acc (np.ndarray): ((max_frames-2) * total_joints * 3,)
    """
    json_files = sorted(glob(os.path.join(task_dir, "*.json")))
    if len(json_files) == 0:
        return None

    total_joints = num_pose + 2 * num_hand  # 33 + 21 + 21 = 75
    fixed_len = total_joints * 3            # x, y, z 좌표 포함

    frames = []
    # ----------------------------
    # ① 프레임별 좌표 읽기
    # ----------------------------
    for jf in json_files[:max_frames]:
        with open(jf, 'r') as f:
            data = json.load(f)

        frame = []
        for key, num in [("pose_landmarks", num_pose),
                         ("left_hand_landmarks", num_hand),
                         ("right_hand_landmarks", num_hand)]:
            lm_list = data.get(key, [])
            if lm_list:
                for lm in lm_list:
                    frame.extend([lm.get("x", 0.0), lm.get("y", 0.0), lm.get("z", 0.0)])
            else:
                frame.extend([0.0] * num * 3)

        frame = frame[:fixed_len] + [0.0] * max(0, fixed_len - len(frame))
        frames.append(frame)

    # 부족한 프레임 0패딩
    while len(frames) < max_frames:
        frames.append([0.0] * fixed_len)

    frames = np.array(frames[:max_frames], dtype=np.float32)  # (T, D)

    # ----------------------------
    # ② velocity (1차 차분)
    # ----------------------------
    diff1 = np.diff(frames, axis=0) if len(frames) > 1 else np.zeros_like(frames)
    # ----------------------------
    # ③ acceleration (2차 차분)
    # ----------------------------
    diff2 = np.diff(frames, n=2, axis=0) if len(frames) > 2 else np.zeros_like(frames)

    # ----------------------------
    # ④ flatten (1D feature vector)
    # ----------------------------
    feat_pos = frames.flatten()
    feat_vel = diff1.flatten()
    feat_acc = diff2.flatten()

    return feat_pos, feat_vel, feat_acc
