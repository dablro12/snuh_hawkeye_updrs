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
import simdjson as json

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
    return {
        "pose_landmarks": landmark_list_to_dict(joint.get("pose_landmarks")),
        "face_landmarks": landmark_list_to_dict(joint.get("face_landmarks")),
        "left_hand_landmarks": landmark_list_to_dict(joint.get("left_hand_landmarks")),
        "right_hand_landmarks": landmark_list_to_dict(joint.get("right_hand_landmarks")),
    }

def mediapipe_holistic_method(IMAGE_FILES: list[str], save_dir:str):
    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=True,
        smooth_segmentation=True,
        refine_face_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as holistic:
        
        pbar = tqdm(total=len(IMAGE_FILES), desc="Processing images", ncols=80, dynamic_ncols=True)
        for idx, file in enumerate(IMAGE_FILES):
            image = cv2.imread(file)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pbar.update(1)
            if image is None:
                continue
            image_height, image_width, _ = image.shape
            results = holistic.process(image)
            annotated_image = image.copy()

            # draw landmarks if available (optionally, as before)
            if results.face_landmarks is not None:
                mp_drawing.draw_landmarks(
                    annotated_image,
                    results.face_landmarks,
                    mp_holistic.FACEMESH_TESSELATION,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )

            if results.pose_landmarks is not None:
                mp_drawing.draw_landmarks(
                    annotated_image,
                    results.pose_landmarks,
                    mp_holistic.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
                )
            if results.left_hand_landmarks is not None:
                mp_drawing.draw_landmarks(
                    annotated_image,
                    results.left_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS,
                    connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style()
                )
            if results.right_hand_landmarks is not None:
                mp_drawing.draw_landmarks(
                    annotated_image,
                    results.right_hand_landmarks,
                    mp_holistic.HAND_CONNECTIONS,
                    connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style()
                )

            # joint_dict 생성 및 바로 직렬화 저장
            joint_dict = joint_to_serializable({
                "pose_landmarks": results.pose_landmarks,
                "face_landmarks": results.face_landmarks,
                "left_hand_landmarks": results.left_hand_landmarks,
                "right_hand_landmarks": results.right_hand_landmarks,
            })

            with open(f"{save_dir}/{idx:06d}.json", "w", encoding="utf-8") as f:
                json.dump(joint_dict, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    data_root_dir = "/project/data/tune_data/images"
    save_root_dir = "/project/data/tune_data/joints/mediapipe"
    subject_dirs = sorted(glob(f"{data_root_dir}/*"))
    
    for subject_dir in tqdm(subject_dirs, desc="Subjects"):
        task_dirs = sorted(glob(f"{subject_dir}/*"))
        for task_dir in tqdm(task_dirs, desc=f"Tasks in {os.path.basename(subject_dir)}"):
            img_files = sorted(glob(f"{task_dir}/*.jpg"))
            save_dir = os.path.join(
                save_root_dir,
                os.path.basename(subject_dir),
                os.path.basename(task_dir)
            )
            os.makedirs(save_dir, exist_ok=True)
            print(len(img_files))
            mediapipe_holistic_method(img_files, save_dir)