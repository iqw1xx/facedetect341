"""
face_recognizer.py
Обёртка над обученной LBPH-моделью: по вырезанному изображению лица
определяет наиболее вероятного человека и уровень уверенности,
затем сопоставляет id с записью в базе данных (имя, категория).
"""

import pickle
import cv2

import config
from src import database


class FaceRecognizer:
    def __init__(self):
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.known_ids = []
        self.loaded = False
        self.reload()

    def reload(self):
        """Перезагружает модель с диска (вызывать после переобучения)."""
        import os
        if os.path.isfile(config.MODEL_PATH) and os.path.isfile(config.LABELS_PATH):
            self.recognizer.read(config.MODEL_PATH)
            with open(config.LABELS_PATH, "rb") as f:
                self.known_ids = pickle.load(f)
            self.loaded = True
        else:
            self.loaded = False

    def identify(self, face_gray):
        """
        Принимает изображение лица в оттенках серого (уже приведённое к FACE_SIZE).
        Возвращает словарь с результатами:
            {
                "person_id": int | None,
                "name": str,
                "category": str,
                "confidence": float | None,   # чем меньше, тем увереннее (метрика LBPH)
                "recognized": bool
            }
        """
        if not self.loaded:
            return {
                "person_id": None,
                "name": config.CATEGORY_UNKNOWN,
                "category": config.CATEGORY_UNKNOWN,
                "confidence": None,
                "recognized": False,
            }

        face_gray = cv2.resize(face_gray, config.FACE_SIZE)
        label_id, confidence = self.recognizer.predict(face_gray)

        if confidence <= config.CONFIDENCE_THRESHOLD and label_id in self.known_ids:
            person = database.get_person(label_id)
            if person is not None:
                return {
                    "person_id": person["id"],
                    "name": person["name"],
                    "category": person["category"],
                    "confidence": confidence,
                    "recognized": True,
                }

        return {
            "person_id": None,
            "name": config.CATEGORY_UNKNOWN,
            "category": config.CATEGORY_UNKNOWN,
            "confidence": confidence,
            "recognized": False,
        }
