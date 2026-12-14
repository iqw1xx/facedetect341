"""
alert_system.py
Логика реагирования на результат распознавания:
  - для человека из чёрного списка -> звуковой сигнал + скриншот + запись в БД
  - для остальных категорий (сотрудник/посетитель/неизвестный) -> просто запись в БД
    (без сигнала тревоги), чтобы не создавать ложных срабатываний.

Такое разделение соответствует типичной логике систем безопасности:
тревога поднимается только по значимому событию, всё остальное — тихий лог.
"""

import os
import sys
import datetime
import cv2

import config
from src import database


def _play_alert_sound():
    """Проигрывает системный сигнал тревоги (кроссплатформенно, без внешних файлов)."""
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.Beep(1000, 400)
        else:
            # Терминальный "звонок" - сработает в большинстве окружений с звуком терминала
            print("\a", end="", flush=True)
    except Exception:
        pass  # звук не критичен для работы системы


def _save_screenshot(frame_bgr, tag: str) -> str:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{tag}_{timestamp}.png"
    path = os.path.join(config.SCREENSHOTS_DIR, filename)
    cv2.imwrite(path, frame_bgr)
    return path


def handle_recognition_result(result: dict, frame_bgr, camera_zone: str = "Камера 1"):
    """
    Принимает результат FaceRecognizer.identify(...) и полный кадр (для скриншота),
    решает, нужна ли тревога, сохраняет скриншот и пишет событие в журнал.
    """
    category = result["category"]
    is_alert = (category == config.CATEGORY_BLACKLIST)

    tag = "ALERT" if is_alert else "event"
    screenshot_path = _save_screenshot(frame_bgr, tag)

    database.log_event(
        person_id=result["person_id"],
        person_name=result["name"],
        category=category,
        confidence=result["confidence"],
        camera_zone=camera_zone,
        screenshot_path=screenshot_path,
    )

    if is_alert:
        _play_alert_sound()

    return is_alert, screenshot_path
