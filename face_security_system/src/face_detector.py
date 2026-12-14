"""
face_detector.py
Отвечает ТОЛЬКО за поиск лиц на кадре (детекция), без распознавания личности.
Используется классификатор Хаара, встроенный в OpenCV — это избавляет
проект от необходимости скачивать дополнительные веса моделей.
"""

import os
import cv2
import config


class FaceDetector:
    def __init__(self, cascade_path: str = config.CASCADE_FRONTAL_PATH):
        if not os.path.isfile(cascade_path):
            raise RuntimeError(
                f"Файл каскада Хаара не найден: {cascade_path}\n"
                "Похоже, в проекте отсутствует папка assets/ с файлом "
                "haarcascade_frontalface_default.xml, либо она была случайно удалена.\n"
                "Скачайте файл вручную из репозитория OpenCV и положите в assets/:\n"
                "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
                "haarcascade_frontalface_default.xml"
            )

        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(
                f"Файл каскада найден ({cascade_path}), но OpenCV не смог его прочитать — "
                "возможно, файл повреждён при скачивании/копировании. "
                "Попробуйте скачать/скопировать его заново."
            )

    def detect(self, frame_bgr):
        """
        Находит лица на кадре.
        Возвращает список прямоугольников (x, y, w, h) в координатах кадра.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # выравнивание гистограммы улучшает детекцию при разном освещении
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=config.DETECTOR_SCALE_FACTOR,
            minNeighbors=config.DETECTOR_MIN_NEIGHBORS,
            minSize=config.DETECTOR_MIN_SIZE,
        )
        return faces, gray

    @staticmethod
    def crop_face(gray_frame, rect, size=config.FACE_SIZE):
        """Вырезает область лица и приводит к единому размеру для LBPH."""
        x, y, w, h = rect
        face = gray_frame[y:y + h, x:x + w]
        face = cv2.resize(face, size, interpolation=cv2.INTER_LINEAR)
        return face
