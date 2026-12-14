"""
dataset_creator.py
Функционал регистрации нового человека в системе: захват серии
фотографий лица с камеры и сохранение их на диск для последующего
обучения модели распознавания.
"""

import os
import cv2

import config
from src.face_detector import FaceDetector


def person_folder(person_id: int, name: str) -> str:
    safe_name = "".join(c for c in name if c.isalnum() or c in (" ", "_", "-")).strip()
    folder = os.path.join(config.DATASET_DIR, f"{person_id}_{safe_name}")
    os.makedirs(folder, exist_ok=True)
    return folder


def capture_samples_from_frame(detector: FaceDetector, frame_bgr, save_dir: str, sample_index: int):
    """
    Ищет лицо на переданном кадре и, если найдено ровно одно лицо,
    сохраняет его как очередной образец датасета.
    Возвращает (успех: bool, прямоугольник лица или None).
    """
    faces, gray = detector.detect(frame_bgr)
    if len(faces) != 1:
        # Для качественного датасета регистрируем только кадры с одним чётким лицом
        return False, (faces[0] if len(faces) else None)

    rect = faces[0]
    face_img = detector.crop_face(gray, rect)
    filename = os.path.join(save_dir, f"{sample_index:03d}.png")
    cv2.imwrite(filename, face_img)
    return True, rect
