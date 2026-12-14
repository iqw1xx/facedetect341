"""
trainer.py
Обучение модели распознавания лиц LBPH (Local Binary Patterns Histograms)
на изображениях, собранных в data/dataset/<id>_<имя>/*.png

LBPH выбран, так как:
  - входит в состав opencv-contrib-python (cv2.face), не требует dlib/CUDA;
  - хорошо работает на CPU и небольших датасетах — то, что нужно для курсового проекта;
  - устойчив к умеренным изменениям освещения.
"""

import os
import pickle
import cv2
import numpy as np

import config


def _iter_dataset():
    """Возвращает пары (изображение_лица, person_id) для всех папок датасета."""
    if not os.path.isdir(config.DATASET_DIR):
        return

    for folder_name in sorted(os.listdir(config.DATASET_DIR)):
        folder_path = os.path.join(config.DATASET_DIR, folder_name)
        if not os.path.isdir(folder_path):
            continue
        try:
            person_id = int(folder_name.split("_", 1)[0])
        except ValueError:
            continue

        for fname in os.listdir(folder_path):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            img_path = os.path.join(folder_path, fname)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, config.FACE_SIZE)
            yield img, person_id


def train_model(progress_callback=None):
    """
    Обучает LBPH-модель на всём датасете и сохраняет результат на диск.
    progress_callback(current, total) — опциональный колбэк для GUI.

    Возвращает (успех: bool, сообщение: str).
    """
    images = []
    labels = []

    samples = list(_iter_dataset())
    total = len(samples)
    if total == 0:
        return False, "Датасет пуст. Сначала зарегистрируйте хотя бы одного человека."

    unique_ids = set()
    for i, (img, person_id) in enumerate(samples):
        images.append(img)
        labels.append(person_id)
        unique_ids.add(person_id)
        if progress_callback:
            progress_callback(i + 1, total)

    if len(unique_ids) < 1:
        return False, "Не найдено ни одного корректного образца."

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(labels))
    recognizer.write(config.MODEL_PATH)

    # labels.pkl хранит просто множество известных id (имена/категории берутся из БД)
    with open(config.LABELS_PATH, "wb") as f:
        pickle.dump(sorted(unique_ids), f)

    return True, f"Модель обучена на {total} изображениях, {len(unique_ids)} человек(а)."


def model_exists() -> bool:
    return os.path.isfile(config.MODEL_PATH) and os.path.isfile(config.LABELS_PATH)
