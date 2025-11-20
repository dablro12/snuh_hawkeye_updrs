import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import animation
from IPython.display import HTML
from tqdm import tqdm
import mediapipe as mp
import os
import tempfile

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

def _normalized_to_pixel_coordinates(normalized_x, normalized_y, image_width, image_height):
    """Normalized 좌표를 픽셀 좌표로 변환"""
    x_px = min(np.floor(normalized_x * image_width).astype(np.int32), image_width - 1)
    y_px = min(np.floor(normalized_y * image_height).astype(np.int32), image_height - 1)
    return x_px, y_px

def _dict_to_landmark_list(landmark_dict_list):
    """
    JSON 딕셔너리 리스트를 MediaPipe LandmarkList 프로토콜 버퍼로 변환
    
    Args:
        landmark_dict_list: [{"x": float, "y": float, "z": float}, ...] 형식의 리스트
    
    Returns:
        MediaPipe LandmarkList 프로토콜 버퍼 객체 또는 None
    """
    if landmark_dict_list is None:
        return None
    
    # MediaPipe LandmarkList 프로토콜 버퍼 생성
    landmark_list = mp.framework.formats.landmark_pb2.NormalizedLandmarkList()
    
    for lm_dict in landmark_dict_list:
        if lm_dict is not None:
            landmark = landmark_list.landmark.add()
            landmark.x = lm_dict.get("x", 0.0)
            landmark.y = lm_dict.get("y", 0.0)
            landmark.z = lm_dict.get("z", 0.0)
    
    return landmark_list

def draw_left_hand_landmarks(image, left_hand_landmarks, image_width=None, image_height=None):
    """
    left_hand_landmarks만 이미지에 그리기 (MediaPipe 공식 스타일 사용)
    
    Args:
        image: 배경 이미지 (None이면 검은 배경 생성)
        left_hand_landmarks: left hand landmark 리스트 (21개) - JSON 딕셔너리 형식
        image_width: 이미지 너비 (None이면 image에서 추출)
        image_height: 이미지 높이 (None이면 image에서 추출)
    """
    if image is None:
        # 이미지가 없으면 검은 배경 생성
        if image_width is None or image_height is None:
            image_width, image_height = 640, 480
        annotated_image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    else:
        annotated_image = image.copy()
        if image_width is None or image_height is None:
            image_height, image_width = image.shape[:2]
    
    if left_hand_landmarks is None:
        return annotated_image
    
    # MediaPipe LandmarkList 프로토콜 버퍼로 변환
    mp_landmarks = _dict_to_landmark_list(left_hand_landmarks)
    if mp_landmarks is None or len(mp_landmarks.landmark) == 0:
        return annotated_image
    
    # MediaPipe 공식 drawing_utils 사용
    mp_drawing.draw_landmarks(
        annotated_image,
        mp_landmarks,
        mp_holistic.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style()
    )
    
    return annotated_image


def draw_right_hand_landmarks(image, right_hand_landmarks, image_width=None, image_height=None):
    """
    right_hand_landmarks만 이미지에 그리기 (MediaPipe 공식 스타일 사용)
    
    Args:
        image: 배경 이미지 (None이면 검은 배경 생성)
        right_hand_landmarks: right hand landmark 리스트 (21개) - JSON 딕셔너리 형식
        image_width: 이미지 너비 (None이면 image에서 추출)
        image_height: 이미지 높이 (None이면 image에서 추출)
    """
    if image is None:
        # 이미지가 없으면 검은 배경 생성
        if image_width is None or image_height is None:
            image_width, image_height = 640, 480
        annotated_image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    else:
        annotated_image = image.copy()
        if image_width is None or image_height is None:
            image_height, image_width = image.shape[:2]
    
    if right_hand_landmarks is None:
        return annotated_image
    
    # MediaPipe LandmarkList 프로토콜 버퍼로 변환
    mp_landmarks = _dict_to_landmark_list(right_hand_landmarks)
    if mp_landmarks is None or len(mp_landmarks.landmark) == 0:
        return annotated_image
    
    # MediaPipe 공식 drawing_utils 사용
    mp_drawing.draw_landmarks(
        annotated_image,
        mp_landmarks,
        mp_holistic.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style()
    )
    
    return annotated_image


def draw_pose_landmarks(image, pose_landmarks, image_width=None, image_height=None):
    """
    pose_landmarks만 이미지에 그리기 (MediaPipe 공식 스타일 사용)
    
    Args:
        image: 배경 이미지 (None이면 검은 배경 생성)
        pose_landmarks: pose landmark 리스트 (33개) - JSON 딕셔너리 형식
        image_width: 이미지 너비 (None이면 image에서 추출)
        image_height: 이미지 높이 (None이면 image에서 추출)
    """
    if image is None:
        # 이미지가 없으면 검은 배경 생성
        if image_width is None or image_height is None:
            image_width, image_height = 640, 480
        annotated_image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    else:
        annotated_image = image.copy()
        if image_width is None or image_height is None:
            image_height, image_width = image.shape[:2]
    
    if pose_landmarks is None:
        return annotated_image
    
    # MediaPipe LandmarkList 프로토콜 버퍼로 변환
    mp_landmarks = _dict_to_landmark_list(pose_landmarks)
    if mp_landmarks is None or len(mp_landmarks.landmark) == 0:
        return annotated_image
    
    # MediaPipe 공식 drawing_utils 사용
    mp_drawing.draw_landmarks(
        annotated_image,
        mp_landmarks,
        mp_holistic.POSE_CONNECTIONS,
        mp_drawing_styles.get_default_pose_landmarks_style()
    )
    
    return annotated_image

# 여러 프레임을 애니메이션으로 시각화
def create_left_hand_animation(left_hand_data, image_width=640, image_height=480, max_frames=None):
    """
    left_hand_landmarks 데이터를 애니메이션으로 시각화
    
    Args:
        left_hand_data: JSON에서 로드한 데이터 리스트
        image_width: 이미지 너비
        image_height: 이미지 높이
        max_frames: 최대 프레임 수 (None이면 전체)
    """
    frames_to_show = left_hand_data[:max_frames] if max_frames else left_hand_data
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(0, image_width)
    ax.set_ylim(image_height, 0)  # y축 반전 (이미지 좌표계)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title("Left Hand Landmarks Animation")
    
    # 초기 이미지 생성
    im = ax.imshow(np.zeros((image_height, image_width, 3), dtype=np.uint8))
    
    def animate(frame_idx):
        if frame_idx >= len(frames_to_show):
            return im
        
        frame_data = frames_to_show[frame_idx]
        left_hand_landmarks = frame_data.get('left_hand_landmarks')
        
        # 검은 배경에 그리기
        hand_image = draw_left_hand_landmarks(None, left_hand_landmarks, image_width, image_height)
        hand_image_rgb = cv2.cvtColor(hand_image, cv2.COLOR_BGR2RGB)
        
        im.set_array(hand_image_rgb)
        ax.set_title(f"Left Hand Landmarks - Frame {frame_idx + 1}/{len(frames_to_show)}")
        
        return im
    
    anim = animation.FuncAnimation(fig, animate, frames=len(frames_to_show), interval=100, blit=False, repeat=True)
    plt.close()
    return HTML(anim.to_jshtml())

# 특정 프레임들을 그리드로 시각화
def visualize_multiple_frames(left_hand_data, frame_indices, cols=4, image_width=640, image_height=480):
    """
    여러 프레임을 그리드로 시각화
    
    Args:
        left_hand_data: JSON에서 로드한 데이터 리스트
        frame_indices: 시각화할 프레임 인덱스 리스트
        cols: 그리드 열 개수
        image_width: 이미지 너비
        image_height: 이미지 높이
    """
    rows = (len(frame_indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    
    if rows == 1:
        axes = axes.reshape(1, -1)
    if cols == 1:
        axes = axes.reshape(-1, 1)
    
    for idx, frame_idx in enumerate(frame_indices):
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]
        
        if frame_idx < len(left_hand_data):
            frame_data = left_hand_data[frame_idx]
            left_hand_landmarks = frame_data.get('left_hand_landmarks')
            
            # 검은 배경에 그리기
            hand_image = draw_left_hand_landmarks(None, left_hand_landmarks, image_width, image_height)
            hand_image_rgb = cv2.cvtColor(hand_image, cv2.COLOR_BGR2RGB)
            
            ax.imshow(hand_image_rgb)
            ax.set_title(f"Frame {frame_idx}")
        else:
            ax.text(0.5, 0.5, f"Frame {frame_idx}\nNot available", 
                   ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
    
    # 빈 subplot 숨기기
    for idx in range(len(frame_indices), rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    
    # 원본 이미지가 있는 경우, 이미지 위에 left_hand_landmarks 그리기
def visualize_left_hand_on_image(image_path, left_hand_landmarks, image_width=None, image_height=None):
    """
    원본 이미지 위에 left_hand_landmarks 그리기
    
    Args:
        image_path: 원본 이미지 경로
        left_hand_landmarks: left hand landmark 리스트
        image_width: 이미지 너비 (None이면 원본 이미지에서 추출)
        image_height: 이미지 높이 (None이면 원본 이미지에서 추출)
    """
    # 원본 이미지 로드
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not load image: {image_path}")
        return None
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # left_hand_landmarks 그리기
    annotated_image = draw_left_hand_landmarks(image_rgb, left_hand_landmarks, image_width, image_height)
    
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.title("Left Hand Landmarks on Original Image")
    plt.axis('off')
    plt.show()
    
    return annotated_image

def _calculate_landmark_bbox(landmarks, padding=0.2):
    """
    landmark들의 bounding box 계산 (normalized 좌표 기준)
    
    Args:
        landmarks: landmark 리스트
        padding: 패딩 비율 (0.2 = 20%)
    
    Returns:
        (min_x, min_y, max_x, max_y) 또는 None
    """
    if landmarks is None:
        return None
    
    valid_landmarks = [lm for lm in landmarks if lm is not None]
    if not valid_landmarks:
        return None
    
    xs = [lm["x"] for lm in valid_landmarks]
    ys = [lm["y"] for lm in valid_landmarks]
    
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    # 패딩 추가
    width = max_x - min_x
    height = max_y - min_y
    padding_x = width * padding
    padding_y = height * padding
    
    min_x = max(0.0, min_x - padding_x)
    max_x = min(1.0, max_x + padding_x)
    min_y = max(0.0, min_y - padding_y)
    max_y = min(1.0, max_y + padding_y)
    
    return (min_x, min_y, max_x, max_y)


def _draw_landmarks_zoomed(image, landmarks, connections, color, image_width, image_height, 
                           bbox=None, zoom_factor=3.0, line_thickness=4, circle_radius=6):
    """
    landmark를 확대해서 그리기 (bounding box 기반)
    
    Args:
        image: 배경 이미지
        landmarks: landmark 리스트
        connections: 연결 정보 (HAND_CONNECTIONS 또는 POSE_CONNECTIONS)
        color: 색상 (RGB)
        image_width: 출력 이미지 너비
        image_height: 출력 이미지 높이
        bbox: bounding box (min_x, min_y, max_x, max_y) 또는 None
        zoom_factor: 확대 배율
        line_thickness: 선 두께
        circle_radius: 점 반지름
    """
    if landmarks is None:
        return image
    
    valid_landmarks = [lm for lm in landmarks if lm is not None]
    if not valid_landmarks:
        return image
    
    # bbox가 없으면 전체 영역 사용
    if bbox is None:
        min_x, min_y, max_x, max_y = 0.0, 0.0, 1.0, 1.0
    else:
        min_x, min_y, max_x, max_y = bbox
    
    bbox_width = max_x - min_x
    bbox_height = max_y - min_y
    
    # 확대된 영역 계산
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    
    zoomed_width = bbox_width / zoom_factor
    zoomed_height = bbox_height / zoom_factor
    
    zoomed_min_x = max(0.0, center_x - zoomed_width / 2.0)
    zoomed_max_x = min(1.0, center_x + zoomed_width / 2.0)
    zoomed_min_y = max(0.0, center_y - zoomed_height / 2.0)
    zoomed_max_y = min(1.0, center_y + zoomed_height / 2.0)
    
    # 좌표 변환 함수 (zoomed 영역을 전체 이미지로 매핑)
    def transform_coord(norm_x, norm_y):
        # normalized 좌표를 zoomed 영역 기준으로 변환
        if zoomed_max_x - zoomed_min_x > 0:
            x_ratio = (norm_x - zoomed_min_x) / (zoomed_max_x - zoomed_min_x)
        else:
            x_ratio = 0.5
        if zoomed_max_y - zoomed_min_y > 0:
            y_ratio = (norm_y - zoomed_min_y) / (zoomed_max_y - zoomed_min_y)
        else:
            y_ratio = 0.5
        
        x_px = int(x_ratio * image_width)
        y_px = int(y_ratio * image_height)
        return max(0, min(image_width - 1, x_px)), max(0, min(image_height - 1, y_px))
    
    # 연결선 그리기
    for connection in connections:
        idx1, idx2 = connection
        if (idx1 < len(landmarks) and idx2 < len(landmarks) and 
            landmarks[idx1] is not None and landmarks[idx2] is not None):
            x1, y1 = transform_coord(landmarks[idx1]["x"], landmarks[idx1]["y"])
            x2, y2 = transform_coord(landmarks[idx2]["x"], landmarks[idx2]["y"])
            cv2.line(image, (x1, y1), (x2, y2), color, line_thickness, cv2.LINE_AA)
    
    # Landmark 점 그리기
    for landmark in valid_landmarks:
        x, y = transform_coord(landmark["x"], landmark["y"])
        cv2.circle(image, (x, y), circle_radius, color, -1, cv2.LINE_AA)
    
    return image


def _calculate_3d_landmark_range(landmark_data_list, landmark_key='left_hand_landmarks'):
    """
    모든 프레임의 landmark 데이터에서 3D 범위 계산 (normalization용)
    
    Args:
        landmark_data_list: 프레임별 landmark 데이터 리스트
        landmark_key: landmark 키 ('left_hand_landmarks', 'right_hand_landmarks', 'pose_landmarks')
    
    Returns:
        (min_x, max_x, min_y, max_y, min_z, max_z) 또는 None
    """
    all_xs, all_ys, all_zs = [], [], []
    
    for frame_data in landmark_data_list:
        landmarks = frame_data.get(landmark_key)
        if landmarks is None:
            continue
        
        valid_landmarks = [lm for lm in landmarks if lm is not None]
        if not valid_landmarks:
            continue
        
        for lm in valid_landmarks:
            all_xs.append(lm.get('x', 0))
            all_ys.append(lm.get('y', 0))
            all_zs.append(lm.get('z', 0))
    
    if not all_xs:
        return None
    
    return (min(all_xs), max(all_xs), min(all_ys), max(all_ys), min(all_zs), max(all_zs))


def _normalize_3d_coordinates(landmarks, range_data, padding=0.1):
    """
    3D landmark 좌표를 정규화된 범위로 변환
    
    Args:
        landmarks: landmark 리스트
        range_data: (min_x, max_x, min_y, max_y, min_z, max_z)
        padding: 패딩 비율
    
    Returns:
        정규화된 landmark 좌표 리스트 (x, y, z)
    """
    if landmarks is None or range_data is None:
        return None
    
    min_x, max_x, min_y, max_y, min_z, max_z = range_data
    
    # 패딩 추가
    width_x = max_x - min_x
    width_y = max_y - min_y
    width_z = max_z - min_z
    
    min_x -= width_x * padding
    max_x += width_x * padding
    min_y -= width_y * padding
    max_y += width_y * padding
    min_z -= width_z * padding
    max_z += width_z * padding
    
    width_x = max_x - min_x
    width_y = max_y - min_y
    width_z = max_z - min_z
    
    normalized_coords = []
    for lm in landmarks:
        if lm is None:
            normalized_coords.append(None)
            continue
        
        x = lm.get('x', 0)
        y = lm.get('y', 0)
        z = lm.get('z', 0)
        
        # 정규화: -1 ~ 1 범위로 변환
        if width_x > 0:
            norm_x = 2 * (x - min_x) / width_x - 1
        else:
            norm_x = 0
        
        if width_y > 0:
            norm_y = 2 * (y - min_y) / width_y - 1
        else:
            norm_y = 0
        
        if width_z > 0:
            norm_z = 2 * (z - min_z) / width_z - 1
        else:
            norm_z = 0
        
        normalized_coords.append((norm_x, norm_y, norm_z))
    
    return normalized_coords


def _plot_3d_landmarks_frame(normalized_coords, connections, color, fig_size=(10, 8), 
                             title="3D Landmarks", ax=None):
    """
    3D 공간에 landmark 그리기 (논문용 전형적인 3D 시각화)
    
    Args:
        normalized_coords: 정규화된 좌표 리스트 [(x, y, z), ...]
        connections: 연결 정보 (HAND_CONNECTIONS 또는 POSE_CONNECTIONS)
        color: 색상 (RGB tuple)
        fig_size: figure 크기
        title: 제목
        ax: 기존 axes (None이면 새로 생성)
    
    Returns:
        matplotlib figure와 axes
    """
    if normalized_coords is None:
        return None, None
    
    valid_coords = [(i, coord) for i, coord in enumerate(normalized_coords) if coord is not None]
    if not valid_coords:
        return None, None
    
    if ax is None:
        fig = plt.figure(figsize=fig_size, facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig = ax.figure
        ax.clear()
    
    # 원래 좌표 그대로 사용 (xy 평면이 바닥면)
    # 연결선 그리기 (더 두껍고 선명하게)
    for connection in connections:
        idx1, idx2 = connection
        if (idx1 < len(normalized_coords) and idx2 < len(normalized_coords) and 
            normalized_coords[idx1] is not None and normalized_coords[idx2] is not None):
            x1, y1, z1 = normalized_coords[idx1]
            x2, y2, z2 = normalized_coords[idx2]
            ax.plot([x1, x2], [y1, y2], [z1, z2], 
                   color=np.array(color) / 255.0, 
                   linewidth=3.0, 
                   alpha=0.9,
                   antialiased=True)
    
    # 점 그리기 (더 크고 선명하게)
    xs, ys, zs = zip(*[coord for _, coord in valid_coords])
    ax.scatter(xs, ys, zs, 
              c=np.array(color) / 255.0, 
              s=80, 
              alpha=0.95,
              edgecolors='white',
              linewidths=0.5,
              depthshade=True)
    
    # 축 레이블 설정 (논문용 스타일)
    ax.set_xlabel('X', fontsize=14, fontweight='bold', labelpad=10)
    ax.set_ylabel('Y', fontsize=14, fontweight='bold', labelpad=10)
    ax.set_zlabel('Z', fontsize=14, fontweight='bold', labelpad=10)
    
    # 제목 스타일 개선
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
    
    # 축 범위 설정 (정규화된 좌표이므로 -1.2 ~ 1.2)
    ax.set_xlim([-1.2, 1.2])
    ax.set_ylim([-1.2, 1.2])
    ax.set_zlim([-1.2, 1.2])
    
    # 그리드 및 축 스타일 개선 (논문용)
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    
    # 축 패널 색상 설정 (연한 회색)
    ax.xaxis.pane.set_edgecolor('lightgray')
    ax.yaxis.pane.set_edgecolor('lightgray')
    ax.zaxis.pane.set_edgecolor('lightgray')
    ax.xaxis.pane.set_alpha(0.1)
    ax.yaxis.pane.set_alpha(0.1)
    ax.zaxis.pane.set_alpha(0.1)
    
    # 축 눈금 스타일 개선
    ax.tick_params(axis='both', which='major', labelsize=10, width=1, length=5)
    ax.tick_params(axis='both', which='minor', labelsize=8, width=0.5, length=3)
    
    # 배경색 설정
    ax.xaxis.pane.set_facecolor('white')
    ax.yaxis.pane.set_facecolor('white')
    ax.zaxis.pane.set_facecolor('white')
    
    # 뷰 각도 설정 (논문용 전형적인 3D 시각화 - xy 평면이 바닥면)
    ax.view_init(elev=20, azim=45)
    
    return fig, ax


def create_left_hand_video(left_hand_data, output_path, image_width=1280, image_height=960, fps=60, max_frames=None, zoom=True):
    """
    left_hand_landmarks 데이터로 3D 비디오 생성
    
    Args:
        left_hand_data: JSON에서 로드한 데이터 리스트
        output_path: 출력 비디오 경로
        image_width: 이미지 너비
        image_height: 이미지 높이
        fps: 프레임 레이트
        max_frames: 최대 프레임 수 (None이면 전체)
        zoom: 사용하지 않음 (3D 시각화에서는 항상 normalization 사용)
    """
    frames_to_use = left_hand_data[:max_frames] if max_frames else left_hand_data
    
    # 전체 프레임에서 3D 범위 계산
    print("Calculating 3D range for normalization...")
    range_data = _calculate_3d_landmark_range(frames_to_use, 'left_hand_landmarks')
    if range_data is None:
        print("No valid landmarks found!")
        return
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp()
    temp_images = []
    
    print(f"Creating 3D left hand video with {len(frames_to_use)} frames...")
    
    # 각 프레임을 3D plot으로 그리고 이미지로 저장
    fig = None
    ax = None
    for idx, frame_data in enumerate(tqdm(frames_to_use, desc="Processing frames")):
        left_hand_landmarks = frame_data.get('left_hand_landmarks')
        
        # 정규화된 좌표 계산
        normalized_coords = _normalize_3d_coordinates(left_hand_landmarks, range_data, padding=0.1)
        
        # 3D plot 생성
        fig, ax = _plot_3d_landmarks_frame(
            normalized_coords, 
            mp_holistic.HAND_CONNECTIONS,
            (0, 255, 0),  # 초록색
            fig_size=(image_width/100, image_height/100),
            title=f"Left Hand Landmarks - Frame {idx+1}/{len(frames_to_use)}",
            ax=ax
        )
        
        if fig is None:
            continue
        
        # 이미지로 저장 (논문용 고해상도)
        temp_image_path = os.path.join(temp_dir, f"frame_{idx:06d}.png")
        fig.savefig(temp_image_path, dpi=150, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', pad_inches=0.1)
        temp_images.append(temp_image_path)
    
    plt.close(fig)
    
    # 이미지들을 비디오로 합치기
    print("Combining frames into video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (image_width, image_height))
    
    for img_path in tqdm(temp_images, desc="Writing video"):
        img = cv2.imread(img_path)
        if img is not None:
            # 이미지 크기 조정
            img_resized = cv2.resize(img, (image_width, image_height))
            out.write(img_resized)
    
    out.release()
    
    # 임시 파일 정리
    for img_path in temp_images:
        try:
            os.remove(img_path)
        except:
            pass
    try:
        os.rmdir(temp_dir)
    except:
        pass
    
    print(f"Left hand 3D video saved to: {output_path}")


def create_right_hand_video(right_hand_data, output_path, image_width=1280, image_height=960, fps=60, max_frames=None, zoom=True):
    """
    right_hand_landmarks 데이터로 3D 비디오 생성
    
    Args:
        right_hand_data: JSON에서 로드한 데이터 리스트
        output_path: 출력 비디오 경로
        image_width: 이미지 너비
        image_height: 이미지 높이
        fps: 프레임 레이트
        max_frames: 최대 프레임 수 (None이면 전체)
        zoom: 사용하지 않음 (3D 시각화에서는 항상 normalization 사용)
    """
    frames_to_use = right_hand_data[:max_frames] if max_frames else right_hand_data
    
    # 전체 프레임에서 3D 범위 계산
    print("Calculating 3D range for normalization...")
    range_data = _calculate_3d_landmark_range(frames_to_use, 'right_hand_landmarks')
    if range_data is None:
        print("No valid landmarks found!")
        return
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp()
    temp_images = []
    
    print(f"Creating 3D right hand video with {len(frames_to_use)} frames...")
    
    # 각 프레임을 3D plot으로 그리고 이미지로 저장
    fig = None
    ax = None
    for idx, frame_data in enumerate(tqdm(frames_to_use, desc="Processing frames")):
        right_hand_landmarks = frame_data.get('right_hand_landmarks')
        
        # 정규화된 좌표 계산
        normalized_coords = _normalize_3d_coordinates(right_hand_landmarks, range_data, padding=0.1)
        
        # 3D plot 생성
        fig, ax = _plot_3d_landmarks_frame(
            normalized_coords, 
            mp_holistic.HAND_CONNECTIONS,
            (255, 0, 0),  # 빨간색
            fig_size=(image_width/100, image_height/100),
            title=f"Right Hand Landmarks - Frame {idx+1}/{len(frames_to_use)}",
            ax=ax
        )
        
        if fig is None:
            continue
        
        # 이미지로 저장 (논문용 고해상도)
        temp_image_path = os.path.join(temp_dir, f"frame_{idx:06d}.png")
        fig.savefig(temp_image_path, dpi=150, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', pad_inches=0.1)
        temp_images.append(temp_image_path)
    
    plt.close(fig)
    
    # 이미지들을 비디오로 합치기
    print("Combining frames into video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (image_width, image_height))
    
    for img_path in tqdm(temp_images, desc="Writing video"):
        img = cv2.imread(img_path)
        if img is not None:
            # 이미지 크기 조정
            img_resized = cv2.resize(img, (image_width, image_height))
            out.write(img_resized)
    
    out.release()
    
    # 임시 파일 정리
    for img_path in temp_images:
        try:
            os.remove(img_path)
        except:
            pass
    try:
        os.rmdir(temp_dir)
    except:
        pass
    
    print(f"Right hand 3D video saved to: {output_path}")


def create_pose_video(pose_data, output_path, image_width=1280, image_height=960, fps=60, max_frames=None, zoom=True):
    """
    pose_landmarks 데이터로 3D 비디오 생성
    
    Args:
        pose_data: JSON에서 로드한 데이터 리스트
        output_path: 출력 비디오 경로
        image_width: 이미지 너비
        image_height: 이미지 높이
        fps: 프레임 레이트
        max_frames: 최대 프레임 수 (None이면 전체)
        zoom: 사용하지 않음 (3D 시각화에서는 항상 normalization 사용)
    """
    frames_to_use = pose_data[:max_frames] if max_frames else pose_data
    
    # 전체 프레임에서 3D 범위 계산
    print("Calculating 3D range for normalization...")
    range_data = _calculate_3d_landmark_range(frames_to_use, 'pose_landmarks')
    if range_data is None:
        print("No valid landmarks found!")
        return
    
    # 임시 디렉토리 생성
    temp_dir = tempfile.mkdtemp()
    temp_images = []
    
    print(f"Creating 3D pose video with {len(frames_to_use)} frames...")
    
    # 각 프레임을 3D plot으로 그리고 이미지로 저장
    fig = None
    ax = None
    for idx, frame_data in enumerate(tqdm(frames_to_use, desc="Processing frames")):
        pose_landmarks = frame_data.get('pose_landmarks')
        
        # 정규화된 좌표 계산
        normalized_coords = _normalize_3d_coordinates(pose_landmarks, range_data, padding=0.1)
        
        # 3D plot 생성
        fig, ax = _plot_3d_landmarks_frame(
            normalized_coords, 
            mp_holistic.POSE_CONNECTIONS,
            (0, 138, 255),  # 파란색
            fig_size=(image_width/100, image_height/100),
            title=f"Pose Landmarks - Frame {idx+1}/{len(frames_to_use)}",
            ax=ax
        )
        
        if fig is None:
            continue
        
        # 이미지로 저장 (논문용 고해상도)
        temp_image_path = os.path.join(temp_dir, f"frame_{idx:06d}.png")
        fig.savefig(temp_image_path, dpi=150, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', pad_inches=0.1)
        temp_images.append(temp_image_path)
    
    plt.close(fig)
    
    # 이미지들을 비디오로 합치기
    print("Combining frames into video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (image_width, image_height))
    
    for img_path in tqdm(temp_images, desc="Writing video"):
        img = cv2.imread(img_path)
        if img is not None:
            # 이미지 크기 조정
            img_resized = cv2.resize(img, (image_width, image_height))
            out.write(img_resized)
    
    out.release()
    
    # 임시 파일 정리
    for img_path in temp_images:
        try:
            os.remove(img_path)
        except:
            pass
    try:
        os.rmdir(temp_dir)
    except:
        pass
    
    print(f"Pose 3D video saved to: {output_path}")

