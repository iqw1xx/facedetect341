"""
gui.py
Графический интерфейс системы на Tkinter. Состоит из вкладок:
  1. "Мониторинг"   - живое видео с камеры, детекция + распознавание в реальном времени
  2. "Регистрация"  - добавление нового человека (съёмка датасета + обучение модели)
  3. "База лиц"     - список зарегистрированных людей, смена категории, удаление
  4. "Журнал"       - история событий (кто, когда, категория, скриншот)
  5. "Настройки"    - индекс камеры, порог уверенности распознавания

Интерфейс сознательно сделан простым и предсказуемым (табы + таблицы + кнопки),
чтобы на защите проекта было легко продемонстрировать каждый модуль отдельно.
"""

import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import cv2
from PIL import Image, ImageTk

import config
from src import database
from src.face_detector import FaceDetector
from src.face_recognizer import FaceRecognizer
from src.dataset_creator import person_folder, capture_samples_from_frame
from src.trainer import train_model, model_exists
from src.video_stream import VideoStream
from src.alert_system import handle_recognition_result


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(config.APP_TITLE)
        self.geometry("1100x700")
        self.minsize(950, 600)

        database.init_db()

        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer()

        self.stream = None                 # VideoStream для вкладки "Мониторинг"
        self.monitoring_active = False
        self.camera_zone_var = tk.StringVar(value="Главный вход")
        self.camera_index_var = tk.IntVar(value=config.DEFAULT_CAMERA_INDEX)
        self.confidence_var = tk.DoubleVar(value=config.CONFIDENCE_THRESHOLD)

        self.access_stream = None          # VideoStream для вкладки "Контроль доступа"
        self.access_active = False
        self.access_unlocked = False
        self.access_last_staff_seen = 0.0

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)

        self.tab_monitor = ttk.Frame(notebook)
        self.tab_access = ttk.Frame(notebook)
        self.tab_enroll = ttk.Frame(notebook)
        self.tab_persons = ttk.Frame(notebook)
        self.tab_logs = ttk.Frame(notebook)
        self.tab_settings = ttk.Frame(notebook)

        # Вкладка «Мониторинг» скрыта из интерфейса (логика сохранена, чтобы ничего не ломалось)
        # notebook.add(self.tab_monitor, text="Мониторинг")
        notebook.add(self.tab_access, text="Контроль доступа (демо)")
        notebook.add(self.tab_enroll, text="Регистрация человека")
        notebook.add(self.tab_persons, text="База лиц")
        notebook.add(self.tab_logs, text="Журнал событий")
        notebook.add(self.tab_settings, text="Настройки")

        self._build_monitor_tab()
        self._build_access_tab()
        self._build_enroll_tab()
        self._build_persons_tab()
        self._build_logs_tab()
        self._build_settings_tab()

        # Обновлять таблицы при переключении на соответствующую вкладку
        notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self._notebook = notebook

    def _on_tab_changed(self, _event):
        current = self._notebook.tab(self._notebook.select(), "text")
        if current == "База лиц":
            self._refresh_persons_table()
        elif current == "Журнал событий":
            self._refresh_logs_table()

    # ------------------------------------------------------------ Мониторинг

    def _build_monitor_tab(self):
        frame = self.tab_monitor

        top_bar = ttk.Frame(frame)
        top_bar.pack(fill="x", padx=10, pady=8)

        ttk.Label(top_bar, text="Зона/камера:").pack(side="left")
        ttk.Entry(top_bar, textvariable=self.camera_zone_var, width=20).pack(side="left", padx=(4, 16))

        self.btn_start = ttk.Button(top_bar, text="Запустить мониторинг", command=self._start_monitoring)
        self.btn_start.pack(side="left", padx=4)
        self.btn_stop = ttk.Button(top_bar, text="Остановить", command=self._stop_monitoring, state="disabled")
        self.btn_stop.pack(side="left", padx=4)

        self.status_label = ttk.Label(top_bar, text="Статус: остановлено", foreground="gray")
        self.status_label.pack(side="left", padx=16)

        if not self.recognizer.loaded:
            ttk.Label(
                frame,
                text="⚠ Модель распознавания ещё не обучена. Зарегистрируйте людей во вкладке "
                     "«Регистрация человека», иначе все лица будут отмечены как «Неизвестный».",
                foreground="#b35c00",
            ).pack(fill="x", padx=10, pady=(0, 6))

        self.video_label = ttk.Label(frame, background="black")
        self.video_label.pack(padx=10, pady=6, fill="both", expand=True)

    def _start_monitoring(self):
        self.recognizer.reload()  # подхватить последнюю обученную модель
        self.stream = VideoStream(camera_index=self.camera_index_var.get())
        if not self.stream.start():
            messagebox.showerror("Ошибка камеры", "Не удалось открыть камеру. Проверьте подключение/индекс камеры.")
            return

        self.monitoring_active = True
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.status_label.config(text="Статус: мониторинг активен", foreground="green")

        self._last_alert_frame_for_person = {}  # чтобы не спамить событиями каждую секунду
        self._monitor_loop()

    def _stop_monitoring(self):
        self.monitoring_active = False
        if self.stream:
            self.stream.stop()
            self.stream = None
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.status_label.config(text="Статус: остановлено", foreground="gray")
        self.video_label.config(image="")

    def _monitor_loop(self):
        if not self.monitoring_active or self.stream is None:
            return

        frame = self.stream.read()
        if frame is not None:
            frame = cv2.flip(frame, 1)  # зеркалим для привычного вида, как в веб-камере
            faces, gray = self.detector.detect(frame)

            for rect in faces:
                x, y, w, h = rect
                face_crop = self.detector.crop_face(gray, rect)
                config.CONFIDENCE_THRESHOLD = self.confidence_var.get()
                result = self.recognizer.identify(face_crop)

                color = config.CATEGORY_COLORS.get(result["category"], (200, 200, 200))
                label = result["name"]
                if result["confidence"] is not None:
                    label += f"  ({result['confidence']:.0f})"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label, (x, max(y - 10, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                self._maybe_log_event(result, frame)

            self._render_frame(frame)

        self.after(30, self._monitor_loop)  # ~30 кадров/сек максимум

    def _maybe_log_event(self, result, frame):
        """Логирует событие не чаще раза в ~5 секунд на одного человека, чтобы не засорять журнал."""
        import time
        key = result["person_id"] if result["recognized"] else "unknown"
        now = time.time()
        last = self._last_alert_frame_for_person.get(key, 0)
        if now - last < 5:
            return
        self._last_alert_frame_for_person[key] = now
        handle_recognition_result(result, frame, camera_zone=self.camera_zone_var.get())

    def _render_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk  # сохраняем ссылку, иначе сборщик мусора удалит картинку
        self.video_label.config(image=imgtk)

    # ------------------------------------------------------ Контроль доступа (демо)

    # Символическое содержимое "защищённых файлов" — имитация экрана оформления
    # багажа/билетов в аэропорту. Реальных данных нет, это только для демонстрации.
    _DEMO_PROTECTED_RECORDS = [
        ("SU-1023", "Иванов И. И.", "Москва → Стамбул", "Багаж: 1 место, 18 кг"),
        ("SU-1024", "Петрова А. С.", "Москва → Дубай", "Багаж: 2 места, 30 кг"),
        ("SU-1025", "Сидоров К. В.", "Москва → Пекин", "Багаж: 1 место, 23 кг"),
        ("SU-1026", "Кузнецова О. П.", "Москва → Рим", "Багаж: без багажа"),
    ]

    def _build_access_tab(self):
        frame = self.tab_access

        intro = (
            "Демонстрация сценария: рабочее место сотрудника аэропорта (регистрация багажа/билетов).\n"
            "Доступ к системе открыт, ТОЛЬКО пока камера видит лицо человека из категории «Сотрудник».\n"
            "Если лицо пропадает из кадра или в кадре чужой человек — доступ к данным блокируется."
        )
        ttk.Label(frame, text=intro, foreground="gray", justify="left").pack(
            fill="x", padx=10, pady=(10, 4))

        top_bar = ttk.Frame(frame)
        top_bar.pack(fill="x", padx=10, pady=4)
        self.access_btn_start = ttk.Button(top_bar, text="Запустить контроль доступа",
                                            command=self._start_access_control)
        self.access_btn_start.pack(side="left")
        self.access_btn_stop = ttk.Button(top_bar, text="Остановить", command=self._stop_access_control,
                                           state="disabled")
        self.access_btn_stop.pack(side="left", padx=6)

        # Разбиваем рабочую область на две колонки: слева камера, справа "защищённые файлы"
        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True, padx=10, pady=10)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        # --- Левая колонка: камера + статус распознавания
        left = ttk.LabelFrame(body, text="Камера рабочего места")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.access_video_label = ttk.Label(left, background="black")
        self.access_video_label.pack(fill="both", expand=True, padx=6, pady=6)

        self.access_status_label = ttk.Label(left, text="Камера не запущена", font=("TkDefaultFont", 11, "bold"))
        self.access_status_label.pack(fill="x", padx=6, pady=(0, 6))

        # --- Правая колонка: имитация защищённой системы (данные пассажиров)
        right = ttk.LabelFrame(body, text="Система оформления билетов и багажа")
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        # Контейнер, поверх которого будет накладываться экран блокировки
        self._access_content_container = ttk.Frame(right)
        self._access_content_container.pack(fill="both", expand=True)

        columns = ("flight", "passenger", "route", "baggage")
        self.access_tree = ttk.Treeview(self._access_content_container, columns=columns, show="headings")
        for col, title in zip(columns, ("Рейс", "Пассажир", "Маршрут", "Багаж")):
            self.access_tree.heading(col, text=title)
        for rec in self._DEMO_PROTECTED_RECORDS:
            self.access_tree.insert("", "end", values=rec)
        self.access_tree.pack(fill="both", expand=True, padx=6, pady=6)

        # Оверлей блокировки — отдельный Frame, который накладывается сверху через place()
        self._access_lock_overlay = tk.Frame(self._access_content_container, bg="#1a1a1a")
        self._access_lock_label = tk.Label(
            self._access_lock_overlay, text="🔒 ДОСТУП ЗАБЛОКИРОВАН",
            fg="#ff5555", bg="#1a1a1a", font=("TkDefaultFont", 16, "bold"),
        )
        self._access_lock_label.pack(expand=True)
        self._access_lock_sub_label = tk.Label(
            self._access_lock_overlay,
            text="Наведите камеру на лицо сотрудника из белого списка",
            fg="#bbbbbb", bg="#1a1a1a", font=("TkDefaultFont", 10),
        )
        self._access_lock_sub_label.pack(pady=(0, 20))

        self._set_access_locked(True)  # по умолчанию система заблокирована

    def _set_access_locked(self, locked: bool):
        """Показывает/скрывает оверлей блокировки поверх 'защищённых' данных."""
        self.access_unlocked = not locked
        if locked:
            self._access_lock_overlay.place(relx=0, rely=0, relwidth=1, relheight=1)
        else:
            self._access_lock_overlay.place_forget()

    def _start_access_control(self):
        self.recognizer.reload()
        self.access_stream = VideoStream(camera_index=self.camera_index_var.get())
        if not self.access_stream.start():
            messagebox.showerror("Ошибка камеры", "Не удалось открыть камеру.")
            return

        self.access_active = True
        self.access_last_staff_seen = 0.0
        self.access_btn_start.config(state="disabled")
        self.access_btn_stop.config(state="normal")
        self._access_loop()

    def _stop_access_control(self):
        self.access_active = False
        if self.access_stream:
            self.access_stream.stop()
            self.access_stream = None
        self.access_btn_start.config(state="normal")
        self.access_btn_stop.config(state="disabled")
        self.access_video_label.config(image="")
        self.access_status_label.config(text="Камера не запущена")
        self._set_access_locked(True)

    def _access_loop(self):
        if not self.access_active or self.access_stream is None:
            return

        import time
        frame = self.access_stream.read()
        if frame is not None:
            frame = cv2.flip(frame, 1)
            faces, gray = self.detector.detect(frame)

            staff_detected_now = False
            best_label = None

            for rect in faces:
                x, y, w, h = rect
                face_crop = self.detector.crop_face(gray, rect)
                result = self.recognizer.identify(face_crop)

                is_staff = result["recognized"] and result["category"] == config.CATEGORY_STAFF
                if is_staff:
                    staff_detected_now = True
                    best_label = result["name"]
                    color = (0, 200, 0)
                else:
                    color = config.CATEGORY_COLORS.get(result["category"], (0, 0, 255))

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, result["name"], (x, max(y - 10, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            now = time.time()
            if staff_detected_now:
                self.access_last_staff_seen = now

            # Разблокировано, только пока сотрудник виден в кадре (плюс небольшой запас
            # ACCESS_GRACE_PERIOD_SECONDS на случай "моргания" детектора).
            should_unlock = (now - self.access_last_staff_seen) <= config.ACCESS_GRACE_PERIOD_SECONDS

            if should_unlock and not self.access_unlocked:
                self._set_access_locked(False)
                self.access_status_label.config(
                    text=f"✅ ДОСТУП РАЗРЕШЁН — {best_label}", foreground="green")
            elif not should_unlock and self.access_unlocked:
                self._set_access_locked(True)
                self.access_status_label.config(
                    text="⛔ ДОСТУП ЗАБЛОКИРОВАН — сотрудник не обнаружен в кадре", foreground="red")
            elif should_unlock:
                self.access_status_label.config(
                    text=f"✅ ДОСТУП РАЗРЕШЁН — {best_label}", foreground="green")
            else:
                self.access_status_label.config(
                    text="⛔ ДОСТУП ЗАБЛОКИРОВАН — сотрудник не обнаружен в кадре", foreground="red")

            self._render_to(self.access_video_label, frame)

        self.after(30, self._access_loop)

    # -------------------------------------------------------------- Регистрация

    def _build_enroll_tab(self):
        frame = self.tab_enroll

        form = ttk.LabelFrame(frame, text="Новый человек")
        form.pack(fill="x", padx=10, pady=10)

        ttk.Label(form, text="Имя и фамилия:").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        self.enroll_name_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.enroll_name_var, width=30).grid(row=0, column=1, padx=6, pady=6)

        ttk.Label(form, text="Категория:").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        self.enroll_category_var = tk.StringVar(value=config.ALL_CATEGORIES[0])
        ttk.Combobox(form, textvariable=self.enroll_category_var, values=config.ALL_CATEGORIES,
                     state="readonly", width=27).grid(row=1, column=1, padx=6, pady=6)

        self.btn_enroll_start = ttk.Button(form, text="Начать съёмку датасета", command=self._start_enrollment)
        self.btn_enroll_start.grid(row=2, column=0, columnspan=2, pady=8)

        self.enroll_progress = ttk.Progressbar(frame, maximum=config.DATASET_SAMPLES_PER_PERSON)
        self.enroll_progress.pack(fill="x", padx=10, pady=(0, 6))

        # Важно: сначала резервируем место СНИЗУ под кнопку обучения (side="bottom"),
        # и только потом даём видео занять оставшееся пространство (expand=True).
        # Если сделать наоборот, видео-панель "съедает" всё окно и кнопка становится невидимой.
        train_frame = ttk.Frame(frame)
        train_frame.pack(side="bottom", fill="x", padx=10, pady=8)
        ttk.Button(train_frame, text="Обучить модель на всём датасете",
                   command=self._retrain_model).pack(side="left")
        self.train_status_label = ttk.Label(train_frame, text="")
        self.train_status_label.pack(side="left", padx=12)

        self.enroll_video_label = ttk.Label(frame, background="black")
        self.enroll_video_label.pack(padx=10, pady=6, fill="both", expand=True)

    def _start_enrollment(self):
        name = self.enroll_name_var.get().strip()
        category = self.enroll_category_var.get()
        if not name:
            messagebox.showwarning("Внимание", "Введите имя человека перед съёмкой.")
            return

        person_id = database.add_person(name, category)
        save_dir = person_folder(person_id, name)

        self.enroll_stream = VideoStream(camera_index=self.camera_index_var.get())
        if not self.enroll_stream.start():
            messagebox.showerror("Ошибка камеры", "Не удалось открыть камеру.")
            return

        self.btn_enroll_start.config(state="disabled")
        self.enroll_progress["value"] = 0
        self._enroll_sample_index = 0
        self._enroll_save_dir = save_dir
        self._enroll_loop()

    def _enroll_loop(self):
        frame = self.enroll_stream.read()
        if frame is not None:
            frame = cv2.flip(frame, 1)
            display = frame.copy()

            if self._enroll_sample_index < config.DATASET_SAMPLES_PER_PERSON:
                success, rect = capture_samples_from_frame(
                    self.detector, frame, self._enroll_save_dir, self._enroll_sample_index
                )
                if rect is not None:
                    x, y, w, h = rect
                    color = (0, 200, 0) if success else (0, 165, 255)
                    cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                if success:
                    self._enroll_sample_index += 1
                    self.enroll_progress["value"] = self._enroll_sample_index
            self._render_to(self.enroll_video_label, display)

        if self._enroll_sample_index < config.DATASET_SAMPLES_PER_PERSON:
            self.after(60, self._enroll_loop)
        else:
            self.enroll_stream.stop()
            self.btn_enroll_start.config(state="normal")
            messagebox.showinfo("Готово", "Съёмка датасета завершена. Теперь нажмите "
                                           "«Обучить модель», чтобы применить изменения.")

    def _retrain_model(self):
        self.train_status_label.config(text="Обучение...")
        self.update_idletasks()

        def worker():
            ok, msg = train_model()
            self.after(0, lambda: self._on_train_done(ok, msg))

        threading.Thread(target=worker, daemon=True).start()

    def _on_train_done(self, ok, msg):
        self.train_status_label.config(text=msg)
        if ok:
            self.recognizer.reload()
            messagebox.showinfo("Обучение завершено", msg)
        else:
            messagebox.showwarning("Обучение не выполнено", msg)

    def _render_to(self, label_widget, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        label_widget.imgtk = imgtk
        label_widget.config(image=imgtk)

    # ------------------------------------------------------------------ База лиц

    def _build_persons_tab(self):
        frame = self.tab_persons

        columns = ("id", "name", "category", "enrolled_at")
        self.persons_tree = ttk.Treeview(frame, columns=columns, show="headings")
        for col, title in zip(columns, ("ID", "Имя", "Категория", "Дата регистрации")):
            self.persons_tree.heading(col, text=title)
        self.persons_tree.pack(fill="both", expand=True, padx=10, pady=10)

        btns = ttk.Frame(frame)
        btns.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(btns, text="Обновить список", command=self._refresh_persons_table).pack(side="left")
        ttk.Button(btns, text="Изменить категорию", command=self._change_category).pack(side="left", padx=6)
        ttk.Button(btns, text="Удалить", command=self._delete_person).pack(side="left", padx=6)

    def _refresh_persons_table(self):
        for row in self.persons_tree.get_children():
            self.persons_tree.delete(row)
        for p in database.get_all_persons():
            self.persons_tree.insert("", "end", values=(p["id"], p["name"], p["category"], p["enrolled_at"]))

    def _selected_person_id(self):
        sel = self.persons_tree.selection()
        if not sel:
            messagebox.showinfo("Выбор", "Сначала выберите человека в таблице.")
            return None
        return int(self.persons_tree.item(sel[0])["values"][0])

    def _change_category(self):
        person_id = self._selected_person_id()
        if person_id is None:
            return
        new_category = simpledialog.askstring(
            "Изменить категорию",
            f"Введите новую категорию ({', '.join(config.ALL_CATEGORIES)}):",
        )
        if new_category and new_category in config.ALL_CATEGORIES:
            database.update_person_category(person_id, new_category)
            self._refresh_persons_table()
        elif new_category:
            messagebox.showwarning("Ошибка", "Категория должна быть одной из предложенных.")

    def _delete_person(self):
        person_id = self._selected_person_id()
        if person_id is None:
            return
        if messagebox.askyesno("Подтверждение", "Удалить человека из базы? "
                                                 "(фотографии датасета останутся на диске)"):
            database.delete_person(person_id)
            self._refresh_persons_table()

    # -------------------------------------------------------------------- Журнал

    def _build_logs_tab(self):
        frame = self.tab_logs

        columns = ("timestamp", "name", "category", "confidence", "zone", "screenshot")
        self.logs_tree = ttk.Treeview(frame, columns=columns, show="headings")
        titles = ("Время", "Имя", "Категория", "Уверенность", "Зона", "Скриншот")
        for col, title in zip(columns, titles):
            self.logs_tree.heading(col, text=title)
        self.logs_tree.pack(fill="both", expand=True, padx=10, pady=10)

        btns = ttk.Frame(frame)
        btns.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(btns, text="Обновить журнал", command=self._refresh_logs_table).pack(side="left")
        ttk.Button(btns, text="Открыть скриншот", command=self._open_selected_screenshot).pack(side="left", padx=6)

    def _refresh_logs_table(self):
        for row in self.logs_tree.get_children():
            self.logs_tree.delete(row)
        for e in database.get_recent_events():
            conf = f"{e['confidence']:.1f}" if e["confidence"] is not None else "-"
            self.logs_tree.insert("", "end", values=(
                e["timestamp"], e["person_name"], e["category"], conf,
                e["camera_zone"], e["screenshot_path"],
            ))

    def _open_selected_screenshot(self):
        sel = self.logs_tree.selection()
        if not sel:
            messagebox.showinfo("Выбор", "Сначала выберите событие в таблице.")
            return
        path = self.logs_tree.item(sel[0])["values"][5]
        if path and os.path.isfile(path):
            img = Image.open(path)
            top = tk.Toplevel(self)
            top.title(os.path.basename(path))
            imgtk = ImageTk.PhotoImage(img)
            lbl = ttk.Label(top, image=imgtk)
            lbl.image = imgtk
            lbl.pack()
        else:
            messagebox.showwarning("Файл не найден", "Скриншот отсутствует на диске.")

    # ----------------------------------------------------------------- Настройки

    def _build_settings_tab(self):
        frame = self.tab_settings

        box = ttk.LabelFrame(frame, text="Параметры камеры и распознавания")
        box.pack(fill="x", padx=10, pady=10)

        ttk.Label(box, text="Индекс камеры (0 — обычно встроенная веб-камера):").grid(
            row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Spinbox(box, from_=0, to=10, textvariable=self.camera_index_var, width=8).grid(
            row=0, column=1, sticky="w", padx=6, pady=6)

        ttk.Label(box, text="Порог уверенности LBPH (меньше = строже):").grid(
            row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Scale(box, from_=30, to=150, variable=self.confidence_var, orient="horizontal",
                  length=220).grid(row=1, column=1, sticky="w", padx=6, pady=6)
        ttk.Label(box, textvariable=self.confidence_var).grid(row=1, column=2, sticky="w")

        note = (
            "Примечание: чем ниже порог, тем меньше ложных распознаваний, но выше риск\n"
            "не узнать зарегистрированного человека при плохом освещении/ракурсе.\n"
            "Рекомендуемый диапазон: 60–90."
        )
        ttk.Label(frame, text=note, foreground="gray").pack(anchor="w", padx=10, pady=10)

    # -------------------------------------------------------------------- Выход

    def _on_close(self):
        self._stop_monitoring()
        self._stop_access_control()
        if hasattr(self, "enroll_stream") and self.enroll_stream:
            self.enroll_stream.stop()
        self.destroy()
