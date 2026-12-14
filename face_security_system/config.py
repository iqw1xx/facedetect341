"""
config.py
Центральный файл конфигурации системы видеонаблюдения.
Здесь собраны все пути, константы и настраиваемые параметры,
чтобы не «размазывать» магические числа по всему коду.
"""

import os
import cv2

# ---------- Базовые пути ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_DIR = os.path.join(DATA_DIR, "dataset")           # фото для обучения (по папке на человека)
MODEL_DIR = os.path.join(DATA_DIR, "trained_model")        # обученная модель LBPH
MODEL_PATH = os.path.join(MODEL_DIR, "trainer.yml")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.pkl")
DB_PATH = os.path.join(DATA_DIR, "database.db")            # SQLite: персоны и события
LOG_DIR = os.path.join(DATA_DIR, "logs")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")     # снимки для журнала событий

for _d in (DATA_DIR, DATASET_DIR, MODEL_DIR, LOG_DIR, SCREENSHOTS_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------- Параметры детекции лиц (Haar Cascade) ----------
# Некоторые сборки opencv-python (особенно под новые версии Python) не
# включают файлы каскадов в пакет. Поэтому сначала ищем файл, который лежит
# прямо в проекте (assets/), и только если его там нет — берём из cv2.data.
_LOCAL_CASCADE = os.path.join(BASE_DIR, "assets", "haarcascade_frontalface_default.xml")
_PACKAGE_CASCADE = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")

if os.path.isfile(_LOCAL_CASCADE):
    CASCADE_FRONTAL_PATH = _LOCAL_CASCADE
else:
    CASCADE_FRONTAL_PATH = _PACKAGE_CASCADE
DETECTOR_SCALE_FACTOR = 1.1
DETECTOR_MIN_NEIGHBORS = 5
DETECTOR_MIN_SIZE = (60, 60)

# ---------- Параметры распознавания (LBPH) ----------
FACE_SIZE = (200, 200)                # размер, к которому приводится лицо перед обучением/предсказанием
DATASET_SAMPLES_PER_PERSON = 40       # сколько кадров снимать при регистрации человека
# Порог уверенности LBPH: чем МЕНЬШЕ значение confidence, тем увереннее совпадение.
# Если confidence выше порога — считаем лицо неопознанным ("Unknown").
CONFIDENCE_THRESHOLD = 75.0

# ---------- Категории лиц ----------
CATEGORY_STAFF = "Сотрудник"
CATEGORY_VISITOR = "Посетитель (доверенный)"
CATEGORY_BLACKLIST = "Чёрный список"
CATEGORY_UNKNOWN = "Неизвестный"

# В выпадающем списке при регистрации оставлена только категория «Сотрудник» (белый список).
# Константы CATEGORY_VISITOR и CATEGORY_BLACKLIST оставлены намеренно: на них ссылается остальной код.
ALL_CATEGORIES = [CATEGORY_STAFF]

# Цвета рамок на видео (BGR) в зависимости от категории
CATEGORY_COLORS = {
    CATEGORY_STAFF: (0, 200, 0),        # зелёный
    CATEGORY_VISITOR: (255, 180, 0),    # голубой
    CATEGORY_BLACKLIST: (0, 0, 255),    # красный
    CATEGORY_UNKNOWN: (0, 165, 255),    # оранжевый
}

# ---------- Камера ----------
DEFAULT_CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------- Демо-модуль "Контроль доступа" (белый список) ----------
# Сколько секунд держать доступ открытым после того, как лицо сотрудника
# пропало из кадра, прежде чем заблокировать. Небольшой запас нужен,
# чтобы случайный "моргающий" кадр детектора (0.1-0.3 сек без лица)
# не приводил к дёрганой блокировке/разблокировке. Поставьте 0, если
# нужна абсолютно мгновенная блокировка без какого-либо запаса.
ACCESS_GRACE_PERIOD_SECONDS = 0.5

# ---------- Прочее ----------
APP_TITLE = "Система видеонаблюдения и распознавания лиц (учебный проект)"
