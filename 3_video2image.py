import cv2 
from glob import glob 
import numpy as np

def _load_video(video_path: str, sample_stride: int = 1) -> np.ndarray:
    """
    video -> load -> array(Num_Frames, H, W, C)
    모든 프레임을 numpy array로 반환합니다.

    빠르게 로드하는 옵션:
    - 프레임 수를 알 수 있을 때 미리 메모리 할당하여 list + stack 비용 제거
    - sample_stride > 1 로 지정하면 지정한 간격으로 프레임 샘플링 (grab 사용)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.empty((0,), dtype=np.uint8)

    # 가능하면 버퍼를 작게 설정 (일부 백엔드만 지원)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    except Exception:
        pass

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    channels = 3

    # stride==1 이고 메타가 유효하면 미리 할당하여 복사/스택 오버헤드 제거
    if sample_stride <= 1 and total_frames > 0 and width > 0 and height > 0:
        frames = np.empty((total_frames, height, width, channels), dtype=np.uint8)
        idx = 0
        while idx < total_frames:
            ret, frame = cap.read()
            if not ret:
                frames = frames[:idx]
                break
            frames[idx] = frame
            idx += 1
        cap.release()
        return frames

    # 그 외: 리스트에 쌓되, stride>1이면 grab()으로 스킵하며 I/O 최소화
    frames_list: list[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames_list.append(frame)
        if sample_stride > 1:
            for _ in range(sample_stride - 1):
                grabbed = cap.grab()
                if not grabbed:
                    break

    cap.release()
    return np.stack(frames_list) if frames_list else np.empty((0,), dtype=np.uint8)


import os 
from tqdm import tqdm
def _save_video(save_dir:str, video_frames:np.ndarray) -> None:
    """
    video_frames(F, H, W, C) -> save -> image
    """
    if not save_dir:
        return None
    
    for frame_idx, frame in tqdm(enumerate(video_frames), total=len(video_frames), desc="Saving video frames"):
        img_save_path = os.path.join(save_dir, f"{frame_idx:06d}.jpg")
        cv2.imwrite(img_save_path, frame)

    return True


if __name__ == "__main__":
    video_root_dir = "/workspace/data/videos_60fps_clip_5"
    save_root_dir = "/workspace/data/images_60fps_clip_5"
    from glob import glob 

    video_files = sorted(glob(f"{video_root_dir}/*.mp4", recursive=True))

    for video_file_path in tqdm(video_files, total=len(video_files), desc="Saving video frames"):
        video_frames = _load_video(video_file_path)

        imgs_save_dir = f"{save_root_dir}/{video_file_path.split('/')[-1].split('.')[0]}"
        os.makedirs(imgs_save_dir, exist_ok=True)
        
        save_result = _save_video(imgs_save_dir, video_frames)
        if save_result is None:
            print(f"Failed to save video frames for {video_file_path}")