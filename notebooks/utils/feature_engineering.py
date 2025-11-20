import numpy as np
from scipy import signal
from scipy.fft import fft, fftfreq

# 하이브리드 버전: 원본 알고리즘 + 안전 기능만 추가
def safe_divide(numerator, denominator, default=0.0):
    """안전한 나눗셈"""
    if denominator == 0 or np.isnan(denominator) or np.isinf(denominator):
        return default
    result = numerator / denominator
    return result if not (np.isnan(result) or np.isinf(result)) else default

def safe_mean(arr, default=0.0):
    """안전한 평균 계산"""
    if len(arr) == 0:
        return default
    arr_clean = arr[~np.isnan(arr)]
    if len(arr_clean) == 0:
        return default
    return np.mean(arr_clean)

def safe_std(arr, default=0.0):
    """안전한 표준편차 계산"""
    if len(arr) == 0:
        return default
    arr_clean = arr[~np.isnan(arr)]
    if len(arr_clean) == 0 or len(arr_clean) == 1:
        return default
    return np.std(arr_clean)

def extract_features_hybrid(gait_df, fps=60):
    """
    하이브리드 버전: 원본 알고리즘 로직 + 안전 기능만 추가
    
|    | Feature Group        | Feature Name       | Required MediaPipe 3D Joints   | Notes                           |
|---:|:---------------------|:-------------------|:-------------------------------|:--------------------------------|
|  0 | Arm Swing            | ArmSwing_Mean      | 16,15                          | 양쪽 손의 전후/상하 흔들림 평균 |
|  1 | Arm Swing            | ArmSwing_Asym      | 16,15                          | 좌우 진폭 차이                  |
|  2 | Arm Swing            | ArmSwing_CV_R      | 16                             | 오른팔 스윙 변동성 (CoV)        |
|  3 | Arm Swing            | ArmSwing_CV_L      | 15                             | 왼팔 스윙 변동성 (CoV)          |
|  4 | Hand 3D              | HandMove_RMS_R     | 16                             | 오른손 3D 이동량 RMS            |
|  5 | Hand 3D              | HandMove_RMS_L     | 15                             | 왼손 3D 이동량 RMS              |
|  6 | Hand 3D              | HandMove_Asym      | 16,15                          | 좌우 비대칭률                   |
|  7 | Gait Spatio-temporal | StepLength_Mean_R  | 28,27                          | 오른발 step length 평균         |
|  8 | Gait Spatio-temporal | StepLength_Mean_L  | 27,28                          | 왼발 step length 평균           |
|  9 | Gait Spatio-temporal | StepLength_Asym    | 27,28                          | Step length 비대칭률            |
| 10 | Gait Spatio-temporal | StepTime_CV        | 27,28                          | 보행 step time 변동성           |
| 11 | Gait Spatio-temporal | Cadence            | 27,28                          | 분당 보행수                     |
| 12 | Turning              | Turn_Duration      | 23,24                          | 회전 전체 시간                  |
| 13 | Turning              | Turn_Speed_Mean    | 23,24                          | 회전 동안 평균 Yaw 속도         |
| 14 | Turning              | Turn_Speed_CV      | 23,24                          | 회전 속도의 변동성              |
| 15 | Turning              | Turn_StopCount     | 23,24                          | 회전 중 멈춘 횟수               |
| 16 | Trunk Sway           | TrunkSway_RMS_ML   | 23,24                          | 좌우 흔들림 RMS                 |
| 17 | Trunk Sway           | TrunkSway_RMS_AP   | 23,24                          | 전후 흔들림 RMS                 |
| 18 | Trunk Sway           | TrunkSway_FreqPeak | 23,24                          | sway에서 가장 강한 주파수 성분  |
    원본 알고리즘의 장점 유지:
    - z축을 전후 방향으로 사용 (Arm Swing)
    - foot separation 기반 step detection
    - 75th percentile turning threshold
    
    개선 버전의 장점 추가:
    - 안전한 수학 연산
    - NaN 처리
    """
    features = {}
    
    # Extract joint coordinates with NaN 처리
    def get_coords(joint_idx, coord):
        col = f'pose_{joint_idx}_{coord}'
        values = gait_df[col].values
        # NaN이 있으면 보간
        mask = ~np.isnan(values)
        if np.any(mask) and np.sum(mask) > 1:
            values = np.interp(np.arange(len(values)), 
                             np.arange(len(values))[mask], 
                             values[mask])
        elif not np.any(mask):
            values = np.zeros_like(values)
        return values
    
    # Left wrist (15)
    left_wrist_x = get_coords(15, 'x')
    left_wrist_y = get_coords(15, 'y')
    left_wrist_z = get_coords(15, 'z')
    
    # Right wrist (16)
    right_wrist_x = get_coords(16, 'x')
    right_wrist_y = get_coords(16, 'y')
    right_wrist_z = get_coords(16, 'z')
    
    # Left hip (23)
    left_hip_x = get_coords(23, 'x')
    left_hip_y = get_coords(23, 'y')
    left_hip_z = get_coords(23, 'z')
    
    # Right hip (24)
    right_hip_x = get_coords(24, 'x')
    right_hip_y = get_coords(24, 'y')
    right_hip_z = get_coords(24, 'z')
    
    # Left ankle (27)
    left_ankle_x = get_coords(27, 'x')
    left_ankle_y = get_coords(27, 'y')
    left_ankle_z = get_coords(27, 'z')
    
    # Right ankle (28)
    right_ankle_x = get_coords(28, 'x')
    right_ankle_y = get_coords(28, 'y')
    right_ankle_z = get_coords(28, 'z')
    
    # ========== ARM SWING FEATURES ==========
    # 원본 알고리즘 유지: z축(전후), y축(상하) 사용
    
    # 1. ArmSwing_Mean
    right_arm_swing_ap = np.abs(np.diff(right_wrist_z))  # z축: 전후
    right_arm_swing_vert = np.abs(np.diff(right_wrist_y))  # y축: 상하
    left_arm_swing_ap = np.abs(np.diff(left_wrist_z))
    left_arm_swing_vert = np.abs(np.diff(left_wrist_y))
    
    arm_swing_combined = np.concatenate([right_arm_swing_ap, right_arm_swing_vert,
                                         left_arm_swing_ap, left_arm_swing_vert])
    features['ArmSwing_Mean'] = safe_mean(arm_swing_combined)
    
    # 2. ArmSwing_Asym
    right_arm_amplitude = safe_mean(np.abs(np.diff(right_wrist_z)) + np.abs(np.diff(right_wrist_y)))
    left_arm_amplitude = safe_mean(np.abs(np.diff(left_wrist_z)) + np.abs(np.diff(left_wrist_y)))
    features['ArmSwing_Asym'] = np.abs(right_arm_amplitude - left_arm_amplitude)
    
    # 3. ArmSwing_CV_R
    right_arm_swing_magnitude = np.sqrt(np.diff(right_wrist_x)**2 + 
                                       np.diff(right_wrist_y)**2 + 
                                       np.diff(right_wrist_z)**2)
    mean_mag = safe_mean(right_arm_swing_magnitude)
    features['ArmSwing_CV_R'] = safe_divide(np.nanstd(right_arm_swing_magnitude), mean_mag)
    
    # 4. ArmSwing_CV_L
    left_arm_swing_magnitude = np.sqrt(np.diff(left_wrist_x)**2 + 
                                      np.diff(left_wrist_y)**2 + 
                                      np.diff(left_wrist_z)**2)
    mean_mag = safe_mean(left_arm_swing_magnitude)
    features['ArmSwing_CV_L'] = safe_divide(np.nanstd(left_arm_swing_magnitude), mean_mag)
    
    # ========== HAND 3D FEATURES ==========
    
    # 5. HandMove_RMS_R
    right_hand_displacement = np.sqrt(np.diff(right_wrist_x)**2 + 
                                      np.diff(right_wrist_y)**2 + 
                                      np.diff(right_wrist_z)**2)
    features['HandMove_RMS_R'] = np.sqrt(safe_mean(right_hand_displacement**2))
    
    # 6. HandMove_RMS_L
    left_hand_displacement = np.sqrt(np.diff(left_wrist_x)**2 + 
                                     np.diff(left_wrist_y)**2 + 
                                     np.diff(left_wrist_z)**2)
    features['HandMove_RMS_L'] = np.sqrt(safe_mean(left_hand_displacement**2))
    
    # 7. HandMove_Asym
    features['HandMove_Asym'] = safe_divide(features['HandMove_RMS_R'], 
                                           features['HandMove_RMS_L'], default=1.0)
    
    # ========== GAIT SPATIO-TEMPORAL FEATURES ==========
    # 원본 알고리즘 유지: foot separation 기반
    
    # 8. StepLength_Mean_R
    forward_displacement = right_ankle_x - left_ankle_x
    right_foot_ahead = forward_displacement > 0
    if np.any(right_foot_ahead):
        peaks, _ = signal.find_peaks(forward_displacement, distance=10)
        if len(peaks) > 0:
            step_lengths_r = forward_displacement[peaks]
            features['StepLength_Mean_R'] = safe_mean(step_lengths_r[step_lengths_r > 0])
        else:
            features['StepLength_Mean_R'] = safe_mean(forward_displacement[forward_displacement > 0])
    else:
        features['StepLength_Mean_R'] = 0
    
    # 9. StepLength_Mean_L
    backward_displacement = left_ankle_x - right_ankle_x
    left_foot_ahead = backward_displacement > 0
    if np.any(left_foot_ahead):
        peaks, _ = signal.find_peaks(backward_displacement, distance=10)
        if len(peaks) > 0:
            step_lengths_l = backward_displacement[peaks]
            features['StepLength_Mean_L'] = safe_mean(step_lengths_l[step_lengths_l > 0])
        else:
            features['StepLength_Mean_L'] = safe_mean(backward_displacement[backward_displacement > 0])
    else:
        features['StepLength_Mean_L'] = 0
    
    # 10. StepLength_Asym
    features['StepLength_Asym'] = safe_divide(features['StepLength_Mean_R'], 
                                              features['StepLength_Mean_L'], default=1.0)
    
    # 11. StepTime_CV
    foot_separation = np.abs(right_ankle_x - left_ankle_x)
    step_peaks, _ = signal.find_peaks(foot_separation, distance=10)
    if len(step_peaks) > 1:
        step_times = np.diff(step_peaks) / fps
        mean_step_time = safe_mean(step_times)
        features['StepTime_CV'] = safe_divide(np.nanstd(step_times), mean_step_time)
    else:
        features['StepTime_CV'] = 0
    
    # 12. Cadence
    if len(step_peaks) > 1:
        total_time = len(gait_df) / fps
        num_steps = len(step_peaks) - 1
        features['Cadence'] = (num_steps / total_time) * 60 if total_time > 0 else 0
    else:
        features['Cadence'] = 0
    
    # ========== TURNING FEATURES ==========
    # 원본 알고리즘 유지: 75th percentile threshold
    
    hip_center_x = (left_hip_x + right_hip_x) / 2
    hip_center_z = (left_hip_z + right_hip_z) / 2
    
    hip_velocity_x = np.diff(hip_center_x)
    hip_velocity_z = np.diff(hip_center_z)
    
    yaw_angles = np.arctan2(hip_velocity_x, hip_velocity_z)
    yaw_velocity = np.diff(yaw_angles)
    yaw_velocity = np.unwrap(yaw_velocity)
    yaw_velocity_deg = np.abs(yaw_velocity) * 180 / np.pi
    
    # NaN 제거
    yaw_velocity_deg = np.nan_to_num(yaw_velocity_deg, nan=0.0)
    
    # 원본 알고리즘: 75th percentile 사용
    if len(yaw_velocity_deg) > 0:
        # 유효한 값만 사용하여 percentile 계산
        valid_velocities = yaw_velocity_deg[yaw_velocity_deg > 0]
        if len(valid_velocities) > 0:
            turn_threshold = np.percentile(valid_velocities, 75)
        else:
            turn_threshold = 0
    else:
        turn_threshold = 0
    
    turning_mask = yaw_velocity_deg > turn_threshold
    
    # 13. Turn_Duration
    features['Turn_Duration'] = np.sum(turning_mask) / fps if np.any(turning_mask) else 0
    
    # 14. Turn_Speed_Mean
    features['Turn_Speed_Mean'] = safe_mean(yaw_velocity_deg[turning_mask]) if np.any(turning_mask) else 0
    
    # 15. Turn_Speed_CV
    if np.any(turning_mask):
        turn_speeds = yaw_velocity_deg[turning_mask]
        mean_speed = safe_mean(turn_speeds)
        features['Turn_Speed_CV'] = safe_divide(np.nanstd(turn_speeds), mean_speed)
    else:
        features['Turn_Speed_CV'] = 0
    
    # 16. Turn_StopCount
    hip_speed = np.sqrt(hip_velocity_x**2 + hip_velocity_z**2)
    stop_threshold = np.percentile(hip_speed, 25) if len(hip_speed) > 0 else 0
    
    if np.any(turning_mask) and len(hip_speed) > 0:
        turning_extended = np.concatenate([[False], turning_mask])
        if len(turning_extended) > len(hip_speed):
            turning_extended = turning_extended[:len(hip_speed)]
        elif len(turning_extended) < len(hip_speed):
            turning_extended = np.pad(turning_extended, (0, len(hip_speed) - len(turning_extended)), 
                                     constant_values=False)
        
        stops_during_turn = (hip_speed < stop_threshold) & turning_extended
        stop_changes = np.diff(np.concatenate([[False], stops_during_turn, [False]]).astype(int))
        features['Turn_StopCount'] = np.sum(stop_changes == 1)
    else:
        features['Turn_StopCount'] = 0
    
    # ========== TRUNK SWAY FEATURES ==========
    
    # 17. TrunkSway_RMS_ML
    ml_displacement = np.diff(hip_center_x)
    features['TrunkSway_RMS_ML'] = np.sqrt(safe_mean(ml_displacement**2))
    
    # 18. TrunkSway_RMS_AP
    ap_displacement = np.diff(hip_center_z)
    features['TrunkSway_RMS_AP'] = np.sqrt(safe_mean(ap_displacement**2))
    
    # 19. TrunkSway_FreqPeak
    combined_sway = np.sqrt(ml_displacement**2 + ap_displacement**2)
    if len(combined_sway) > 10:
        fft_vals = np.abs(fft(combined_sway))
        freqs = fftfreq(len(combined_sway), 1/fps)
        
        positive_freqs = freqs[:len(freqs)//2]
        positive_fft = fft_vals[:len(fft_vals)//2]
        
        if len(positive_fft) > 1:
            peak_idx = np.argmax(positive_fft[1:]) + 1
            features['TrunkSway_FreqPeak'] = abs(positive_freqs[peak_idx])
        else:
            features['TrunkSway_FreqPeak'] = 0
    else:
        features['TrunkSway_FreqPeak'] = 0
    
    return features

# 최적화된 버전: outlier_interval_ratio 문제 해결
def extract_finger_tapping_features_optimized(finger_df, fps=60, hand='right'):
    """
|    | Feature Group           | Feature Name            | Required MediaPipe 3D Joints   | Notes                                                |
|---:|:------------------------|:------------------------|:-------------------------------|:-----------------------------------------------------|
|  0 | Time/Rhythm             | tap_frequency           | 4,8,12,16,20                   | Distance time-series for tap detection               |
|  1 | Time/Rhythm             | ITI_mean                | 4,8,12,16,20                   | Inter-tap intervals                                  |
|  2 | Time/Rhythm             | ITI_cv                  | 4,8,12,16,20                   | Rhythm irregularity                                  |
|  3 | Time/Rhythm             | outlier_interval_ratio  | 4,8,12,16,20                   | Long/short interval outliers                         |
|  4 | Amplitude               | amp_mean                | 4,8,12,16,20                   | Amplitude per tap (max-min distance)                 |
|  5 | Amplitude               | amp_cv                  | 4,8,12,16,20                   | Amplitude variability                                |
|  6 | Amplitude               | amp_decrement           | 4,8,12,16,20                   | First vs last segment amplitude drop                 |
|  7 | Sequence Accuracy       | sequence_correct_ratio  | 4,8,12,16,20                   | Check correct pattern 2→3→4→5→4→3→2                  |
|  8 | Sequence Accuracy       | repeat_error_ratio      | 4,8,12,16,20                   | Same finger tapped twice (e.g., 2→2)                 |
|  9 | Sequence Accuracy       | wrong_finger_ratio      | 4,8,12,16,20                   | Non-target finger distance < target finger distance  |
| 10 | Overflow/selectivity    | overflow_ratio          | 4,8,12,16,20                   | Non-target finger movement vs target finger movement |
| 11 | Hand opening/separation | max_hand_spread         | 0, 8,12,16,20                  | Average spread: Wrist?TIP distance                   |
| 12 | Hand opening/separation | separation_fail_rate    | 4,8,12,16,20                   | Failed to lift finger sufficiently between taps      |
| 13 | Hand opening/separation | contact_dwell_time_mean | 4,8,12,16,20                   | Duration finger stays touching (low distance)        |
    최적화 버전: Final 버전 기반 + outlier 문제 해결
    - 탭 감지 후 이상치 제거
    - 더 안정적인 탭 간격 계산
    """
    features = {}
    
    hand_prefix = f'{hand}_hand'
    finger_tips = {
        2: (8, 'Index'),
        3: (12, 'Middle'),
        4: (16, 'Ring'),
        5: (20, 'Pinky')
    }
    
    # 손목 좌표 (NaN 처리)
    wrist_x = finger_df[f'{hand_prefix}_0_x'].values.copy()
    wrist_y = finger_df[f'{hand_prefix}_0_y'].values.copy()
    wrist_z = finger_df[f'{hand_prefix}_0_z'].values.copy()
    
    # NaN이 있으면 보간
    def interpolate_nan(arr):
        mask = ~np.isnan(arr)
        if np.any(mask) and np.sum(mask) > 1:
            return np.interp(np.arange(len(arr)), 
                            np.arange(len(arr))[mask], 
                            arr[mask])
        elif not np.any(mask):
            return np.zeros_like(arr)
        return arr
    
    wrist_x = interpolate_nan(wrist_x)
    wrist_y = interpolate_nan(wrist_y)
    wrist_z = interpolate_nan(wrist_z)
    
    wrist_pos = np.column_stack([wrist_x, wrist_y, wrist_z])
    
    # 각 손가락 좌표 및 거리
    finger_distances = {}
    for finger_num, (landmark_idx, name) in finger_tips.items():
        x = finger_df[f'{hand_prefix}_{landmark_idx}_x'].values.copy()
        y = finger_df[f'{hand_prefix}_{landmark_idx}_y'].values.copy()
        z = finger_df[f'{hand_prefix}_{landmark_idx}_z'].values.copy()
        
        # NaN이 있으면 보간
        x = interpolate_nan(x)
        y = interpolate_nan(y)
        z = interpolate_nan(z)
        
        finger_pos = np.column_stack([x, y, z])
        
        distances = np.sqrt(np.sum((finger_pos - wrist_pos)**2, axis=1))
        # NaN이 있으면 0으로 대체
        distances = np.nan_to_num(distances, nan=0.0)
        finger_distances[finger_num] = distances
    
    # 각 손가락별로 탭 감지
    all_taps = []
    
    for finger_num in [2, 3, 4, 5]:
        distances = finger_distances[finger_num]
        mean_dist = safe_mean(distances)
        std_dist = safe_std(distances)
        
        tap_threshold = mean_dist - 1.5 * std_dist
        inverted_distances = -distances
        
        peaks, properties = signal.find_peaks(
            inverted_distances,
            distance=int(fps * 0.2),
            prominence=std_dist * 0.3,
            height=-tap_threshold
        )
        
        for peak_idx in peaks:
            if distances[peak_idx] > tap_threshold:
                continue
            
            window_size = int(fps * 0.2)
            start_idx = max(0, peak_idx - window_size)
            end_idx = min(len(distances), peak_idx + window_size)
            window_dist = distances[start_idx:end_idx]
            
            if len(window_dist) > 0:
                amplitude = np.max(window_dist) - np.min(window_dist)
                if amplitude > std_dist * 0.1:
                    all_taps.append((peak_idx, finger_num, amplitude))
    
    # 시간 순서대로 정렬
    all_taps.sort(key=lambda x: x[0])
    
    if len(all_taps) == 0:
        return {f'tap_frequency': 0, 'ITI_mean': 0, 'ITI_cv': 0, 'outlier_interval_ratio': 0,
                'amp_mean': 0, 'amp_cv': 0, 'amp_decrement': 0, 'sequence_correct_ratio': 0,
                'repeat_error_ratio': 0, 'wrong_finger_ratio': 0, 'overflow_ratio': 0,
                'max_hand_spread': 0, 'separation_fail_rate': 0, 'contact_dwell_time_mean': 0}
    
    tap_frames = np.array([t[0] for t in all_taps])
    tap_fingers = np.array([t[1] for t in all_taps])
    tap_amplitudes = np.array([t[2] for t in all_taps])
    
    # 이상치 제거: 탭 간격이 비정상적으로 짧거나 긴 탭 제거
    if len(tap_frames) > 2:
        iti = np.diff(tap_frames) / fps
        median_iti = np.median(iti)
        # IQR 기반으로 더 정교한 이상치 제거
        q1 = np.percentile(iti, 25)
        q3 = np.percentile(iti, 75)
        iqr = q3 - q1
        # IQR 기반 임계값 사용 (더 정교함)
        lower_bound = max(0, q1 - 1.5 * iqr)  # 최소 0 이상
        upper_bound = q3 + 1.5 * iqr
        
        valid_mask = np.ones(len(tap_frames), dtype=bool)
        for i in range(len(iti)):
            if iti[i] < lower_bound or iti[i] > upper_bound:
                # 두 탭 중 하나를 제거 (더 작은 진폭을 가진 탭 제거)
                if i < len(tap_amplitudes) - 1:
                    if tap_amplitudes[i] < tap_amplitudes[i+1]:
                        valid_mask[i] = False
                    else:
                        valid_mask[i+1] = False
        
        tap_frames = tap_frames[valid_mask]
        tap_fingers = tap_fingers[valid_mask]
        tap_amplitudes = tap_amplitudes[valid_mask]
    
    # ========== TIME/RHYTHM FEATURES ==========
    
    total_time = len(finger_df) / fps
    features['tap_frequency'] = len(tap_frames) / total_time if total_time > 0 else 0
    
    if len(tap_frames) > 1:
        iti = np.diff(tap_frames) / fps
        # NaN이나 0 이하 값 제거
        iti = iti[iti > 0]
        iti = np.nan_to_num(iti, nan=0.0)
        iti = iti[iti > 0]  # 다시 0 제거
        
        if len(iti) > 0:
            features['ITI_mean'] = safe_mean(iti)
            mean_iti = features['ITI_mean']
            features['ITI_cv'] = safe_divide(safe_std(iti), mean_iti)
            
            if mean_iti > 0 and len(iti) > 1:
                # IQR (Interquartile Range) 기반 이상치 감지 (더 통계적으로 안정적)
                # Q1, Q3 계산
                q1 = np.percentile(iti, 25)
                q3 = np.percentile(iti, 75)
                iqr = q3 - q1
                
                if iqr > 0:
                    # IQR 기반 이상치 임계값: Q1 - 1.5*IQR 미만 또는 Q3 + 1.5*IQR 초과
                    # 더 관대한 임계값으로 조정 (1.5 대신 2.0 사용)
                    lower_bound = q1 - 2.0 * iqr
                    upper_bound = q3 + 2.0 * iqr
                    
                    outliers = (iti < lower_bound) | (iti > upper_bound)
                    features['outlier_interval_ratio'] = np.sum(outliers) / len(iti)
                else:
                    features['outlier_interval_ratio'] = 0
            else:
                features['outlier_interval_ratio'] = 0
        else:
            # 탭이 2개 이상이지만 유효한 간격이 없는 경우
            features['ITI_mean'] = 0
            features['ITI_cv'] = 0
            features['outlier_interval_ratio'] = 0
    else:
        features['ITI_mean'] = 0
        features['ITI_cv'] = 0
        features['outlier_interval_ratio'] = 0
    
    # ========== AMPLITUDE FEATURES ==========
    
    features['amp_mean'] = safe_mean(tap_amplitudes)
    mean_amp = features['amp_mean']
    features['amp_cv'] = safe_divide(safe_std(tap_amplitudes), mean_amp) if mean_amp > 0 else 0
    
    if len(tap_amplitudes) >= 6:
        first_segment = tap_amplitudes[:len(tap_amplitudes)//3]
        last_segment = tap_amplitudes[-len(tap_amplitudes)//3:]
        first_mean = safe_mean(first_segment)
        last_mean = safe_mean(last_segment)
        features['amp_decrement'] = safe_divide(first_mean - last_mean, first_mean)
    else:
        features['amp_decrement'] = 0
    
    # ========== SEQUENCE ACCURACY FEATURES ==========
    
    target_sequence = np.array([2, 3, 4, 5, 4, 3, 2])
    
    if len(tap_fingers) >= len(target_sequence):
        correct_count = 0
        total_sequences = 0
        for i in range(len(tap_fingers) - len(target_sequence) + 1):
            sequence = tap_fingers[i:i+len(target_sequence)]
            if np.array_equal(sequence, target_sequence):
                correct_count += 1
            total_sequences += 1
        features['sequence_correct_ratio'] = correct_count / total_sequences if total_sequences > 0 else 0
    else:
        features['sequence_correct_ratio'] = 0
    
    if len(tap_fingers) > 1:
        repeats = np.sum(tap_fingers[1:] == tap_fingers[:-1])
        features['repeat_error_ratio'] = repeats / (len(tap_fingers) - 1)
    else:
        features['repeat_error_ratio'] = 0
    
    if len(tap_fingers) > 0:
        valid_fingers = np.array([2, 3, 4, 5])
        wrong_fingers = np.sum(~np.isin(tap_fingers, valid_fingers))
        features['wrong_finger_ratio'] = wrong_fingers / len(tap_fingers)
    else:
        features['wrong_finger_ratio'] = 0
    
    # ========== OVERFLOW/SELECTIVITY FEATURES ==========
    
    if len(tap_fingers) > 0:
        target_fingers = set(tap_fingers)
        all_fingers = set([2, 3, 4, 5])
        non_target_fingers = all_fingers - target_fingers
        
        if len(target_fingers) > 0 and len(non_target_fingers) > 0:
            target_movements = []
            for f in target_fingers:
                dist_diff = np.abs(np.diff(finger_distances[f]))
                target_movements.extend(dist_diff)
            
            non_target_movements = []
            for f in non_target_fingers:
                dist_diff = np.abs(np.diff(finger_distances[f]))
                non_target_movements.extend(dist_diff)
            
            target_mean = safe_mean(np.array(target_movements))
            non_target_mean = safe_mean(np.array(non_target_movements))
            features['overflow_ratio'] = safe_divide(non_target_mean, target_mean)
        else:
            features['overflow_ratio'] = 0
    else:
        features['overflow_ratio'] = 0
    
    # ========== HAND OPENING/SEPARATION FEATURES ==========
    
    all_finger_distances = np.array([finger_distances[f] for f in [2, 3, 4, 5]])
    mean_finger_distances = np.nanmean(all_finger_distances, axis=0)
    # NaN 제거 후 최대값 계산
    mean_finger_distances_clean = mean_finger_distances[~np.isnan(mean_finger_distances)]
    features['max_hand_spread'] = np.max(mean_finger_distances_clean) if len(mean_finger_distances_clean) > 0 else 0
    
    mean_distance = safe_mean(mean_finger_distances)
    separation_threshold = mean_distance * 0.7
    if len(tap_frames) > 1:
        separation_fails = 0
        for i in range(len(tap_frames) - 1):
            start_idx = tap_frames[i]
            end_idx = tap_frames[i + 1]
            between_tap_distances = mean_finger_distances[start_idx:end_idx]
            # NaN 제거 후 최대값 계산
            between_tap_distances_clean = between_tap_distances[~np.isnan(between_tap_distances)]
            if len(between_tap_distances_clean) > 0:
                max_separation = np.max(between_tap_distances_clean)
                if max_separation < separation_threshold:
                    separation_fails += 1
        features['separation_fail_rate'] = separation_fails / (len(tap_frames) - 1) if len(tap_frames) > 1 else 0
    else:
        features['separation_fail_rate'] = 0
    
    # ========== CONTACT DWELL TIME ==========
    min_distances = np.nanmin(all_finger_distances, axis=0)
    # NaN이 있으면 0으로 대체
    min_distances = np.nan_to_num(min_distances, nan=0.0)
    mean_min_distance = safe_mean(min_distances)
    std_min_distance = safe_std(min_distances)
    contact_threshold = mean_min_distance - 1.5 * std_min_distance
    
    contact_periods = []
    
    for tap_frame in tap_frames:
        window_size = int(fps * 0.1)
        start_idx = max(0, tap_frame - window_size)
        end_idx = min(len(min_distances), tap_frame + window_size)
        
        window_distances = min_distances[start_idx:end_idx]
        contact_mask = window_distances < contact_threshold
        
        if np.any(contact_mask):
            contact_start = None
            for i, is_contact in enumerate(contact_mask):
                if is_contact and contact_start is None:
                    contact_start = start_idx + i
                elif not is_contact and contact_start is not None:
                    contact_duration = (start_idx + i - contact_start) / fps
                    if contact_duration > 0.01:
                        contact_periods.append(contact_duration)
                    contact_start = None
            
            if contact_start is not None:
                contact_duration = (end_idx - contact_start) / fps
                if contact_duration > 0.01:
                    contact_periods.append(contact_duration)
    
    features['contact_dwell_time_mean'] = safe_mean(np.array(contact_periods))
    
    return features