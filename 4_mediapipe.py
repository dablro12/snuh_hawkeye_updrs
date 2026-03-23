import os

# 코드 5-25: mediapipe/tensorflow 로그/경고 완전 차단 (STDERR까지)
# 반드시 selection 영역 상단부에서 환경변수와 경고 필터 등 모든 로그를 엄격히 차단하도록 설정

# 1. 가장 먼저 모든 로그와 경고를 최대한 막는다
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # tensorflow, cv2 등
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import warnings 
warnings.filterwarnings("ignore")
try:
    import absl.logging
    absl.logging.set_verbosity('fatal')
    absl.logging.set_stderrthreshold('fatal')
except Exception:
    pass

import logging
logging.getLogger().setLevel(logging.FATAL)
logging.getLogger("absl").setLevel(logging.FATAL)
logging.getLogger("tensorflow").setLevel(logging.FATAL)
logging.getLogger("tensorflow_hub").setLevel(logging.FATAL)
logging.getLogger("mediapipe").setLevel(logging.FATAL)

from PIL import Image
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm
from glob import glob
import json
import pandas as pd

try:
    from scipy import signal
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not available. Some filters (butterworth, savgol) will be disabled.") 

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_holistic = mp.solutions.holistic
BG_COLOR = (192, 192, 192) # gray

base_options = mp.tasks.BaseOptions(model_asset_path='gesture_recognizer.task', delegate=mp.tasks.BaseOptions.Delegate.GPU)


def landmark_list_to_dict(landmark_list):
    if landmark_list is None:
        return None
    # Mediapipe's landmark_list is a protobuf object
    return [
        {
            "x": lm.x,
            "y": lm.y,
            "z": lm.z,
            **({"visibility": lm.visibility} if hasattr(lm, "visibility") else {})
        }
        for lm in landmark_list.landmark
    ]

def joint_to_serializable(joint):
    """
    joint를 JSON 직렬화 가능한 형태로 변환
    joint가 이미 dict 형태(보간된 결과)인 경우 그대로 반환
    MediaPipe landmark 객체인 경우 dict로 변환 (face 제외)
    """
    # 이미 dict 형태인지 확인 (보간된 결과)
    if isinstance(joint, dict):
        # dict의 값들이 이미 dict 형태인지 확인
        if joint.get("pose_landmarks") is None or isinstance(joint.get("pose_landmarks"), list):
            return joint  # 이미 직렬화 가능한 형태
        # MediaPipe 객체가 포함된 경우 변환
        return {
            "pose_landmarks": landmark_list_to_dict(joint.get("pose_landmarks")),
            "left_hand_landmarks": landmark_list_to_dict(joint.get("left_hand_landmarks")),
            "right_hand_landmarks": landmark_list_to_dict(joint.get("right_hand_landmarks")),
        }
    # MediaPipe landmark 객체인 경우
    return {
        "pose_landmarks": landmark_list_to_dict(joint.get("pose_landmarks")),
        "left_hand_landmarks": landmark_list_to_dict(joint.get("left_hand_landmarks")),
        "right_hand_landmarks": landmark_list_to_dict(joint.get("right_hand_landmarks")),
    }

def flatten_landmarks_for_csv(joint_dict):
    """
    중첩된 landmark 구조를 CSV용 평탄화된 딕셔너리로 변환
    각 landmark의 x, y, z를 별도 컬럼으로 만듦
    """
    flattened = {}
    
    # Pose landmarks (33개)
    pose = joint_dict.get("pose_landmarks")
    if pose:
        for i, lm in enumerate(pose):
            flattened[f"pose_{i}_x"] = lm.get("x", None)
            flattened[f"pose_{i}_y"] = lm.get("y", None)
            flattened[f"pose_{i}_z"] = lm.get("z", None)
    else:
        # None인 경우 빈 값으로 채움 (pose는 최대 33개)
        for i in range(33):
            flattened[f"pose_{i}_x"] = None
            flattened[f"pose_{i}_y"] = None
            flattened[f"pose_{i}_z"] = None
    
    # Left hand landmarks (21개)
    left_hand = joint_dict.get("left_hand_landmarks")
    if left_hand:
        for i, lm in enumerate(left_hand):
            flattened[f"left_hand_{i}_x"] = lm.get("x", None)
            flattened[f"left_hand_{i}_y"] = lm.get("y", None)
            flattened[f"left_hand_{i}_z"] = lm.get("z", None)
    else:
        # None인 경우 빈 값으로 채움 (hand는 최대 21개)
        for i in range(21):
            flattened[f"left_hand_{i}_x"] = None
            flattened[f"left_hand_{i}_y"] = None
            flattened[f"left_hand_{i}_z"] = None
    
    # Right hand landmarks (21개)
    right_hand = joint_dict.get("right_hand_landmarks")
    if right_hand:
        for i, lm in enumerate(right_hand):
            flattened[f"right_hand_{i}_x"] = lm.get("x", None)
            flattened[f"right_hand_{i}_y"] = lm.get("y", None)
            flattened[f"right_hand_{i}_z"] = lm.get("z", None)
    else:
        # None인 경우 빈 값으로 채움 (hand는 최대 21개)
        for i in range(21):
            flattened[f"right_hand_{i}_x"] = None
            flattened[f"right_hand_{i}_y"] = None
            flattened[f"right_hand_{i}_z"] = None
    
    return flattened


def interpolate_missing_landmarks(joint_list, max_window=12, method='exponential'):
    """
    결측치를 앞뒤 프레임 기반으로 보간
    
    Args:
        joint_list: MediaPipe 결과 리스트 (각 요소는 pose/left_hand/right_hand landmarks 포함, face 제외)
        max_window: 최대 검색 범위 (1~max_window 프레임)
        method: 'exponential', 'linear', 'gaussian'
    
    Returns:
        보간된 joint_list
    """
    num_frames = len(joint_list)
    if num_frames == 0:
        return joint_list
    
    # 각 landmark 타입별로 처리 (face_landmarks 제외)
    landmark_types = ['pose_landmarks', 'left_hand_landmarks', 'right_hand_landmarks']
    
    # landmark_list를 dict 형태로 변환 (보간 작업을 위해)
    dict_list = []
    for joint in joint_list:
        # 이미 dict 형태인지 확인
        if isinstance(joint, dict) and (joint.get("pose_landmarks") is None or isinstance(joint.get("pose_landmarks"), list)):
            dict_list.append(joint)  # 이미 dict 형태
        else:
            dict_list.append({
                'pose_landmarks': landmark_list_to_dict(joint.get('pose_landmarks')) if hasattr(joint, 'get') else None,
                'left_hand_landmarks': landmark_list_to_dict(joint.get('left_hand_landmarks')) if hasattr(joint, 'get') else None,
                'right_hand_landmarks': landmark_list_to_dict(joint.get('right_hand_landmarks')) if hasattr(joint, 'get') else None,
            })
    
    # 각 landmark 타입에 대해 보간 수행
    for landmark_type in landmark_types:
        # 해당 타입의 landmark 개수 확인 (첫 번째 유효한 프레임에서)
        num_landmarks = None
        for frame_idx in range(num_frames):
            if dict_list[frame_idx][landmark_type] is not None:
                num_landmarks = len(dict_list[frame_idx][landmark_type])
                break
        
        if num_landmarks is None:
            continue  # 해당 타입의 landmark가 없으면 스킵
        
        # 각 landmark 포인트에 대해 보간 수행
        for landmark_idx in range(num_landmarks):
            # 각 프레임에서 해당 landmark의 좌표 추출
            coords = []
            for frame_idx in range(num_frames):
                landmark_data = dict_list[frame_idx][landmark_type]
                if landmark_data is not None and landmark_idx < len(landmark_data) and landmark_data[landmark_idx] is not None:
                    coords.append({
                        'x': landmark_data[landmark_idx]['x'],
                        'y': landmark_data[landmark_idx]['y'],
                        'z': landmark_data[landmark_idx]['z'],
                        'visibility': landmark_data[landmark_idx].get('visibility', 1.0)
                    })
                else:
                    coords.append(None)
            
            # 결측치 위치 찾기 및 보간
            for frame_idx in range(num_frames):
                if coords[frame_idx] is not None:
                    continue  # 이미 유효한 값이 있으면 스킵
                
                # 앞뒤 max_window 범위에서 유효한 값 검색
                valid_before = []  # (distance, coord)
                valid_after = []   # (distance, coord)
                
                for offset in range(1, max_window + 1):
                    # 이전 프레임 검색
                    if frame_idx - offset >= 0 and coords[frame_idx - offset] is not None:
                        valid_before.append((offset, coords[frame_idx - offset]))
                    # 이후 프레임 검색
                    if frame_idx + offset < num_frames and coords[frame_idx + offset] is not None:
                        valid_after.append((offset, coords[frame_idx + offset]))
                
                # 보간할 값이 없으면 스킵
                if not valid_before and not valid_after:
                    continue
                
                # 가중치 계산 및 보간
                total_weight = 0.0
                interpolated_x = 0.0
                interpolated_y = 0.0
                interpolated_z = 0.0
                interpolated_visibility = 0.0
                
                # 이전 프레임들에 대한 가중치
                for distance, coord in valid_before:
                    if method == 'exponential':
                        weight = np.exp(-distance)
                    elif method == 'linear':
                        weight = 1.0 / distance
                    elif method == 'gaussian':
                        weight = np.exp(-(distance ** 2) / (2 * (max_window / 2) ** 2))
                    else:
                        weight = 1.0 / distance  # default to linear
                    
                    total_weight += weight
                    interpolated_x += coord['x'] * weight
                    interpolated_y += coord['y'] * weight
                    interpolated_z += coord['z'] * weight
                    interpolated_visibility += coord.get('visibility', 1.0) * weight
                
                # 이후 프레임들에 대한 가중치
                for distance, coord in valid_after:
                    if method == 'exponential':
                        weight = np.exp(-distance)
                    elif method == 'linear':
                        weight = 1.0 / distance
                    elif method == 'gaussian':
                        weight = np.exp(-(distance ** 2) / (2 * (max_window / 2) ** 2))
                    else:
                        weight = 1.0 / distance  # default to linear
                    
                    total_weight += weight
                    interpolated_x += coord['x'] * weight
                    interpolated_y += coord['y'] * weight
                    interpolated_z += coord['z'] * weight
                    interpolated_visibility += coord.get('visibility', 1.0) * weight
                
                # 가중 평균 계산
                if total_weight > 0:
                    interpolated_x /= total_weight
                    interpolated_y /= total_weight
                    interpolated_z /= total_weight
                    interpolated_visibility /= total_weight
                    
                    # 보간된 값으로 업데이트
                    if dict_list[frame_idx][landmark_type] is None:
                        # landmark 리스트가 None이면 초기화
                        dict_list[frame_idx][landmark_type] = [None] * num_landmarks
                    
                    if dict_list[frame_idx][landmark_type][landmark_idx] is None:
                        dict_list[frame_idx][landmark_type][landmark_idx] = {}
                    
                    dict_list[frame_idx][landmark_type][landmark_idx] = {
                        'x': interpolated_x,
                        'y': interpolated_y,
                        'z': interpolated_z,
                        'visibility': interpolated_visibility
                    }
    
    # dict_list를 원래 MediaPipe landmark 객체 형태로 변환할 수 없으므로,
    # dict 형태로 반환 (overlay 그리기와 JSON 저장에 사용)
    return dict_list


def smooth_landmarks(joint_list, filter_type='moving_average', **filter_params):
    """
    Landmark 데이터에 적응형 필터링을 적용하여 speckle noise만 제거하고 실제 움직임은 보존
    
    변화량 기반 적응형 필터링: 작은 변화(speckle noise)만 필터링하고 큰 변화(실제 움직임)는 유지
    
    Args:
        joint_list: landmark 데이터 리스트 (dict 형태)
        filter_type: 필터 타입
            - 'moving_average': 이동 평균 필터 (window_size 필요, 기본값: 3)
            - 'ema': 지수 이동 평균 (alpha 필요, 기본값: 0.5)
            - 'savgol': Savitzky-Golay 필터 (window_length, polyorder 필요, 기본값: 3, 2)
            - 'butterworth': Butterworth 저주파 필터 (cutoff, fs 필요, 기본값: 0.3, 60)
            - 'median': 중앙값 필터 (kernel_size 필요, 기본값: 3)
            - 'kalman': 간단한 Kalman 필터 (process_noise, measurement_noise 필요, 기본값: 0.05, 0.05)
            - 'combined': 여러 필터 조합 (filters 리스트 필요, 예: ['moving_average', 'butterworth'])
        **filter_params: 필터별 파라미터
            - noise_threshold: 변화량 임계값 (기본값: 데이터 범위의 1%, 자동 계산)
                이 값보다 작은 변화는 필터링하고, 큰 변화는 원본에 가깝게 유지
    
    Returns:
        필터링된 joint_list
    """
    num_frames = len(joint_list)
    if num_frames == 0:
        return joint_list
    
    # dict 형태로 변환 (이미 dict일 수도 있음)
    dict_list = []
    for joint in joint_list:
        if isinstance(joint, dict) and (joint.get("pose_landmarks") is None or isinstance(joint.get("pose_landmarks"), list)):
            dict_list.append(joint)
        else:
            dict_list.append({
                'pose_landmarks': landmark_list_to_dict(joint.get('pose_landmarks')) if hasattr(joint, 'get') else None,
                'left_hand_landmarks': landmark_list_to_dict(joint.get('left_hand_landmarks')) if hasattr(joint, 'get') else None,
                'right_hand_landmarks': landmark_list_to_dict(joint.get('right_hand_landmarks')) if hasattr(joint, 'get') else None,
            })
    
    landmark_types = ['pose_landmarks', 'left_hand_landmarks', 'right_hand_landmarks']
    
    # 각 landmark 타입에 대해 필터링 수행
    for landmark_type in landmark_types:
        # 해당 타입의 landmark 개수 확인
        num_landmarks = None
        for frame_idx in range(num_frames):
            if dict_list[frame_idx][landmark_type] is not None:
                num_landmarks = len(dict_list[frame_idx][landmark_type])
                break
        
        if num_landmarks is None:
            continue
        
        # 각 landmark 포인트에 대해 필터링 수행
        for landmark_idx in range(num_landmarks):
            # 각 프레임에서 해당 landmark의 좌표 추출
            coords_x = []
            coords_y = []
            coords_z = []
            coords_visibility = []
            valid_mask = []
            
            for frame_idx in range(num_frames):
                landmark_data = dict_list[frame_idx][landmark_type]
                if landmark_data is not None and landmark_idx < len(landmark_data) and landmark_data[landmark_idx] is not None:
                    coords_x.append(landmark_data[landmark_idx]['x'])
                    coords_y.append(landmark_data[landmark_idx]['y'])
                    coords_z.append(landmark_data[landmark_idx]['z'])
                    coords_visibility.append(landmark_data[landmark_idx].get('visibility', 1.0))
                    valid_mask.append(True)
                else:
                    coords_x.append(0.0)
                    coords_y.append(0.0)
                    coords_z.append(0.0)
                    coords_visibility.append(0.0)
                    valid_mask.append(False)
            
            # 유효한 데이터가 없으면 스킵
            if not any(valid_mask):
                continue
            
            # 필터링 적용
            coords_x = np.array(coords_x)
            coords_y = np.array(coords_y)
            coords_z = np.array(coords_z)
            coords_visibility = np.array(coords_visibility)
            
            # 필터링된 좌표 계산
            filtered_x = _apply_filter(coords_x, filter_type, valid_mask, **filter_params)
            filtered_y = _apply_filter (coords_y, filter_type, valid_mask, **filter_params)
            filtered_z = _apply_filter(coords_z, filter_type, valid_mask, **filter_params)
            filtered_visibility = _apply_filter(coords_visibility, filter_type, valid_mask, **filter_params)
            
            # 필터링된 값으로 업데이트 (유효한 프레임에만)
            for frame_idx in range(num_frames):
                if valid_mask[frame_idx]:
                    if dict_list[frame_idx][landmark_type] is None:
                        dict_list[frame_idx][landmark_type] = [None] * num_landmarks
                    if dict_list[frame_idx][landmark_type][landmark_idx] is None:
                        dict_list[frame_idx][landmark_type][landmark_idx] = {}
                    
                    dict_list[frame_idx][landmark_type][landmark_idx].update({
                        'x': filtered_x[frame_idx],
                        'y': filtered_y[frame_idx],
                        'z': filtered_z[frame_idx],
                        'visibility': filtered_visibility[frame_idx]
                    })
    
    return dict_list


def _apply_filter(data, filter_type, valid_mask, **params):
    """
    단일 차원 데이터에 필터 적용
    변화량 기반 적응형 필터링: 작은 변화(speckle noise)만 필터링하고 큰 변화(실제 움직임)는 유지
    """
    data = np.array(data)
    filtered = data.copy()
    
    # 변화량 임계값 (기본값: 데이터 범위의 1%)
    noise_threshold = params.get('noise_threshold', None)
    if noise_threshold is None:
        valid_data = data[valid_mask]
        if len(valid_data) > 0:
            data_range = np.max(valid_data) - np.min(valid_data)
            noise_threshold = data_range * 0.01  # 1% of data range
        else:
            noise_threshold = 0.001
    
    if filter_type == 'moving_average':
        window_size = params.get('window_size', 3)  # 기본값을 3으로 줄임 (더 약한 필터링)
        if window_size % 2 == 0:
            window_size += 1  # 홀수로 만들기
        window_size = max(3, min(window_size, len(data) // 2))
        
        # 유효한 데이터에만 적용
        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) < window_size:
            return filtered
        
        # 적응형 이동 평균 적용
        for i in range(len(data)):
            if valid_mask[i]:
                # 이전/다음 프레임과의 변화량 계산
                change_before = 0.0
                change_after = 0.0
                if i > 0 and valid_mask[i-1]:
                    change_before = abs(data[i] - data[i-1])
                if i < len(data) - 1 and valid_mask[i+1]:
                    change_after = abs(data[i] - data[i+1])
                
                # 변화량이 임계값보다 크면 필터링 강도 감소 (실제 움직임 보존)
                if change_before > noise_threshold or change_after > noise_threshold:
                    # 큰 변화: 매우 작은 window로만 필터링 (거의 원본 유지)
                    small_window = 3
                    start = max(0, i - small_window // 2)
                    end = min(len(data), i + small_window // 2 + 1)
                    window_data = data[start:end]
                    window_valid = valid_mask[start:end]
                    if np.any(window_valid):
                        # 원본에 가까운 값으로 약하게 필터링
                        filtered[i] = 0.7 * data[i] + 0.3 * np.mean(window_data[window_valid])
                else:
                    # 작은 변화: 정상적인 필터링 적용 (speckle noise 제거)
                    start = max(0, i - window_size // 2)
                    end = min(len(data), i + window_size // 2 + 1)
                    window_data = data[start:end]
                    window_valid = valid_mask[start:end]
                    if np.any(window_valid):
                        filtered[i] = np.mean(window_data[window_valid])
    
    elif filter_type == 'ema':
        alpha = params.get('alpha', 0.5)  # 기본값을 0.5로 높임 (더 약한 필터링)
        ema_value = None
        for i in range(len(data)):
            if valid_mask[i]:
                if ema_value is None:
                    ema_value = data[i]
                else:
                    # 변화량 계산
                    change = abs(data[i] - ema_value)
                    # 큰 변화면 alpha를 높여서 원본에 가깝게 유지
                    adaptive_alpha = alpha if change <= noise_threshold else 0.8
                    ema_value = adaptive_alpha * data[i] + (1 - adaptive_alpha) * ema_value
                filtered[i] = ema_value
    
    elif filter_type == 'savgol':
        if not SCIPY_AVAILABLE:
            print("Warning: scipy not available, using moving_average instead")
            return _apply_filter(data, 'moving_average', valid_mask, **params)
        
        window_length = params.get('window_length', 3)  # 기본값을 3으로 줄임
        polyorder = params.get('polyorder', 2)
        
        if window_length % 2 == 0:
            window_length += 1
        window_length = max(3, min(window_length, len(data) // 2))
        polyorder = min(polyorder, window_length - 1)
        
        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) >= window_length:
            try:
                # Savitzky-Golay 필터 적용
                filtered_data = signal.savgol_filter(data[valid_mask], window_length, polyorder)
                # 변화량 기반 적응형 적용
                for idx, i in enumerate(valid_indices):
                    if idx > 0 and idx < len(valid_indices) - 1:
                        change = abs(data[i] - filtered_data[idx])
                        if change > noise_threshold:
                            # 큰 변화면 원본에 가깝게 유지
                            filtered[i] = 0.7 * data[i] + 0.3 * filtered_data[idx]
                        else:
                            filtered[i] = filtered_data[idx]
                    else:
                        filtered[i] = filtered_data[idx]
            except:
                # 실패 시 이동 평균으로 대체
                return _apply_filter(data, 'moving_average', valid_mask, window_size=window_length)
    
    elif filter_type == 'butterworth':
        if not SCIPY_AVAILABLE:
            print("Warning: scipy not available, using moving_average instead")
            return _apply_filter(data, 'moving_average', valid_mask, **params)
        
        cutoff = params.get('cutoff', 0.3)  # 기본값을 0.3으로 높임 (더 약한 필터링, 더 높은 주파수 통과)
        fs = params.get('fs', 60.0)  # 샘플링 주파수
        order = params.get('order', 2)
        
        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) < 4:
            return filtered
        
        try:
            nyquist = fs / 2
            normal_cutoff = cutoff / nyquist
            b, a = signal.butter(order, normal_cutoff, btype='low')
            filtered_data = signal.filtfilt(b, a, data[valid_mask])
            # 변화량 기반 적응형 적용
            for idx, i in enumerate(valid_indices):
                if idx > 0 and idx < len(valid_indices) - 1:
                    change = abs(data[i] - filtered_data[idx])
                    if change > noise_threshold:
                        # 큰 변화면 원본에 가깝게 유지
                        filtered[i] = 0.7 * data[i] + 0.3 * filtered_data[idx]
                    else:
                        filtered[i] = filtered_data[idx]
                else:
                    filtered[i] = filtered_data[idx]
        except:
            return filtered
    
    elif filter_type == 'median':
        kernel_size = params.get('kernel_size', 3)  # 기본값을 3으로 줄임
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, min(kernel_size, len(data) // 2))
        
        for i in range(len(data)):
            if valid_mask[i]:
                # 변화량 계산
                change_before = 0.0
                change_after = 0.0
                if i > 0 and valid_mask[i-1]:
                    change_before = abs(data[i] - data[i-1])
                if i < len(data) - 1 and valid_mask[i+1]:
                    change_after = abs(data[i] - data[i+1])
                
                # 큰 변화면 작은 kernel 사용 (실제 움직임 보존)
                if change_before > noise_threshold or change_after > noise_threshold:
                    small_kernel = 3
                    start = max(0, i - small_kernel // 2)
                    end = min(len(data), i + small_kernel // 2 + 1)
                    window_data = data[start:end]
                    window_valid = valid_mask[start:end]
                    if np.any(window_valid):
                        # 원본에 가까운 값으로 약하게 필터링
                        median_val = np.median(window_data[window_valid])
                        filtered[i] = 0.7 * data[i] + 0.3 * median_val
                else:
                    # 작은 변화: 정상적인 median 필터링
                    start = max(0, i - kernel_size // 2)
                    end = min(len(data), i + kernel_size // 2 + 1)
                    window_data = data[start:end]
                    window_valid = valid_mask[start:end]
                    if np.any(window_valid):
                        filtered[i] = np.median(window_data[window_valid])
    
    elif filter_type == 'kalman':
        process_noise = params.get('process_noise', 0.05)  # 기본값을 높임 (더 빠른 반응)
        measurement_noise = params.get('measurement_noise', 0.05)  # 기본값을 낮춤 (측정 신뢰도 증가)
        
        # 간단한 1D Kalman 필터
        state = None
        error_cov = 1.0
        
        for i in range(len(data)):
            if valid_mask[i]:
                if state is None:
                    state = data[i]
                else:
                    # 변화량 계산
                    change = abs(data[i] - state)
                    
                    # 예측 단계
                    error_cov += process_noise
                    
                    # 큰 변화면 measurement_noise를 낮춰서 원본에 가깝게 유지
                    adaptive_measurement_noise = measurement_noise if change <= noise_threshold else measurement_noise * 0.1
                    
                    # 업데이트 단계
                    kalman_gain = error_cov / (error_cov + adaptive_measurement_noise)
                    state = state + kalman_gain * (data[i] - state)
                    error_cov = (1 - kalman_gain) * error_cov
                
                filtered[i] = state
    
    elif filter_type == 'combined':
        filters = params.get('filters', ['moving_average'])
        result = data.copy()
        for ftype in filters:
            fparams = params.get(f'{ftype}_params', {})
            result = _apply_filter(result, ftype, valid_mask, **fparams)
        return result
    
    return filtered


def _normalized_to_pixel_coordinates(normalized_x, normalized_y, image_width, image_height):
    """Normalized 좌표를 픽셀 좌표로 변환"""
    x_px = min(np.floor(normalized_x * image_width).astype(np.int32), image_width - 1)
    y_px = min(np.floor(normalized_y * image_height).astype(np.int32), image_height - 1)
    return x_px, y_px


def draw_landmarks_from_dict(image, landmarks_dict):
    """
    딕셔너리 형태의 landmark 데이터를 이미지에 그리기
    """
    annotated_image = image.copy()
    image_height, image_width = image.shape[:2]
    
    # Pose landmarks 그리기
    if landmarks_dict.get("pose_landmarks"):
        pose_landmarks = landmarks_dict["pose_landmarks"]
        valid_pose_landmarks = [lm for lm in pose_landmarks if lm is not None]
        if valid_pose_landmarks:
            # Connection 그리기
            for connection in mp_holistic.POSE_CONNECTIONS:
                idx1, idx2 = connection
                if (idx1 < len(pose_landmarks) and idx2 < len(pose_landmarks) and 
                    pose_landmarks[idx1] is not None and pose_landmarks[idx2] is not None):
                    x1, y1 = _normalized_to_pixel_coordinates(
                        pose_landmarks[idx1]["x"], pose_landmarks[idx1]["y"], image_width, image_height)
                    x2, y2 = _normalized_to_pixel_coordinates(
                        pose_landmarks[idx2]["x"], pose_landmarks[idx2]["y"], image_width, image_height)
                    cv2.line(annotated_image, (x1, y1), (x2, y2), (0, 138, 255), 2, cv2.LINE_AA)
            # Landmark 점 그리기
            for landmark in valid_pose_landmarks:
                x, y = _normalized_to_pixel_coordinates(landmark["x"], landmark["y"], image_width, image_height)
                cv2.circle(annotated_image, (x, y), 3, (0, 138, 255), -1, cv2.LINE_AA)
    
    # Left hand landmarks 그리기
    if landmarks_dict.get("left_hand_landmarks"):
        left_hand_landmarks = landmarks_dict["left_hand_landmarks"]
        valid_left_hand_landmarks = [lm for lm in left_hand_landmarks if lm is not None]
        if valid_left_hand_landmarks:
            # Connection 그리기
            for connection in mp_holistic.HAND_CONNECTIONS:
                idx1, idx2 = connection
                if (idx1 < len(left_hand_landmarks) and idx2 < len(left_hand_landmarks) and 
                    left_hand_landmarks[idx1] is not None and left_hand_landmarks[idx2] is not None):
                    x1, y1 = _normalized_to_pixel_coordinates(
                        left_hand_landmarks[idx1]["x"], left_hand_landmarks[idx1]["y"], image_width, image_height)
                    x2, y2 = _normalized_to_pixel_coordinates(
                        left_hand_landmarks[idx2]["x"], left_hand_landmarks[idx2]["y"], image_width, image_height)
                    cv2.line(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2, cv2.LINE_AA)
            # Landmark 점 그리기
            for landmark in valid_left_hand_landmarks:
                x, y = _normalized_to_pixel_coordinates(landmark["x"], landmark["y"], image_width, image_height)
                cv2.circle(annotated_image, (x, y), 3, (0, 255, 0), -1, cv2.LINE_AA)
    
    # Right hand landmarks 그리기
    if landmarks_dict.get("right_hand_landmarks"):
        right_hand_landmarks = landmarks_dict["right_hand_landmarks"]
        valid_right_hand_landmarks = [lm for lm in right_hand_landmarks if lm is not None]
        if valid_right_hand_landmarks:
            # Connection 그리기
            for connection in mp_holistic.HAND_CONNECTIONS:
                idx1, idx2 = connection
                if (idx1 < len(right_hand_landmarks) and idx2 < len(right_hand_landmarks) and 
                    right_hand_landmarks[idx1] is not None and right_hand_landmarks[idx2] is not None):
                    x1, y1 = _normalized_to_pixel_coordinates(
                        right_hand_landmarks[idx1]["x"], right_hand_landmarks[idx1]["y"], image_width, image_height)
                    x2, y2 = _normalized_to_pixel_coordinates(
                        right_hand_landmarks[idx2]["x"], right_hand_landmarks[idx2]["y"], image_width, image_height)
                    cv2.line(annotated_image, (x1, y1), (x2, y2), (255, 0, 0), 2, cv2.LINE_AA)
            # Landmark 점 그리기
            for landmark in valid_right_hand_landmarks:
                x, y = _normalized_to_pixel_coordinates(landmark["x"], landmark["y"], image_width, image_height)
                cv2.circle(annotated_image, (x, y), 3, (255, 0, 0), -1, cv2.LINE_AA)
    
    return annotated_image


def mediapipe_holistic_method(IMAGE_FILES, max_window=12, method='exponential', save_path=None, save_json_path=None,
                              filter_type=None, **filter_params):
    """
    MediaPipe Holistic으로 이미지들을 처리하고 보간 및 필터링 적용
    
    Args:
        IMAGE_FILES: 이미지 파일 경로 리스트
        max_window: 보간 시 최대 검색 범위 (기본값: 12)
        method: 보간 방법 ('exponential', 'linear', 'gaussian', None) (기본값: 'exponential')
               None이면 보간하지 않음
        save_path: CSV 저장 경로 (None이면 저장하지 않음)
        save_json_path: JSON 저장 경로 (None이면 저장하지 않음)
        filter_type: 필터 타입 (None이면 필터링 안함)
            - 'moving_average': 이동 평균 필터
            - 'ema': 지수 이동 평균
            - 'savgol': Savitzky-Golay 필터
            - 'butterworth': Butterworth 저주파 필터
            - 'median': 중앙값 필터
            - 'kalman': Kalman 필터
            - 'combined': 여러 필터 조합
        **filter_params: 필터별 파라미터
            - noise_threshold: 변화량 임계값 (기본값: 자동 계산, 데이터 범위의 1%)
            - moving_average: window_size (기본값: 3)
            - ema: alpha (기본값: 0.5)
            - savgol: window_length (기본값: 3), polyorder (기본값: 2)
            - butterworth: cutoff (기본값: 0.3), fs (기본값: 60), order (기본값: 2)
            - median: kernel_size (기본값: 3)
            - kalman: process_noise (기본값: 0.05), measurement_noise (기본값: 0.05)
            - combined: filters (리스트), 각 필터별 _params 딕셔너리
    
    Returns:
        joint_list: 보간 및 필터링된 landmark 데이터 (dict 형태)
        overlay_images: overlay 이미지 배열 (None일 수 있음)
    """
    joint_list = list()
    images = list()  # 원본 이미지 저장
    
    # 1단계: 모든 이미지 처리하여 joint_list 수집
    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        smooth_segmentation=True,
        refine_face_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as holistic:
        
        pbar = tqdm(total=len(IMAGE_FILES), desc="Processing images", ncols=80, dynamic_ncols=True)
        for idx, file in enumerate(IMAGE_FILES):
            image = cv2.imread(file)
            if image is None:
                pbar.update(1)
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(image)
            
            results = holistic.process(image)
            
            joint_list.append({
                "pose_landmarks": results.pose_landmarks,
                "left_hand_landmarks": results.left_hand_landmarks,
                "right_hand_landmarks": results.right_hand_landmarks,
            })
            pbar.update(1)
        pbar.close()
    
    # 2단계: 보간 적용 (옵션)
    if method is not None:
        print(f"Applying interpolation (method={method}, max_window={max_window})...")
        joint_list = interpolate_missing_landmarks(joint_list, max_window=max_window, method=method)
    else:
        # 보간을 사용하지 않을 때는 MediaPipe 객체를 dict로 변환
        joint_list = [joint_to_serializable(joint) for joint in joint_list]
    
    # 2.5단계: 필터링 적용 (옵션)
    if filter_type is not None:
        print(f"Applying smoothing filter (type={filter_type})...")
        joint_list = smooth_landmarks(joint_list, filter_type=filter_type, **filter_params)
    
    # 3단계: 보간 및 필터링된 결과로 overlay 이미지 생성
    overlay_images = None
    if images:
        overlay_images = list()
        pbar = tqdm(total=len(images), desc="Creating overlay images", ncols=80, dynamic_ncols=True)
        for idx, image in enumerate(images):
            if idx < len(joint_list):
                annotated_image = draw_landmarks_from_dict(image, joint_list[idx])
                overlay_images.append(annotated_image)
            else:
                overlay_images.append(image)
            pbar.update(1)
        pbar.close()
        overlay_images = np.array(overlay_images)
    
    # 4단계: JSON 저장 (옵션)
    if save_json_path:
        print(f"Saving JSON to {save_json_path}...")
        serializable_joints = [joint_to_serializable(joint) for joint in joint_list]
        json_dir = os.path.dirname(save_json_path)
        if json_dir:
            os.makedirs(json_dir, exist_ok=True)
        with open(save_json_path, 'w') as f:
            json.dump(serializable_joints, f, indent=2)
        print(f"JSON saved successfully.")
    
    # 5단계: CSV 저장 (옵션)
    if save_path:
        # CSV로 저장하기 위해 평탄화된 데이터로 변환
        flattened_list = [flatten_landmarks_for_csv(joint) for joint in joint_list]
        df = pd.DataFrame(flattened_list)
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"CSV saved to: {save_path}")
    
    return joint_list, overlay_images
            
if __name__ == "__main__":
    data_root_dir = "/workspace/data/images_60fps_clip_5"
    save_root_dir = "/workspace/data/joints_60fps_clip_5"
    subject_dirs = sorted(glob(f"{data_root_dir}/*"))
    
    for subject_dir in tqdm(subject_dirs, desc="Subjects"):
        img_files = sorted(glob(f"{subject_dir}/*.jpg"))
        save_path = f"{save_root_dir}/{subject_dir.split('/')[-1]}.csv"
        print(f"encoding {len(img_files)} images")
        mediapipe_holistic_method(img_files, max_window=15, method='exponential', save_path=save_path, save_json_path=None)