"""The three Windows setup screens. Only the Tk thread touches widgets."""

import ctypes
import json
import math
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

import setup_windows as engine
from setup_integration import create_desktop_shortcut
from setup_sizes import GIB, MIB, transfer_progress, transfer_size
from setup_speakers import FILES as SPEAKER_FILES


BG, WELL, STROKE = "#1f2031", "#252637", "#484b60"
FG, MUTED, ACCENT = "#eff1fb", "#bec5d8", "#abc7ff"
OK, WARN = "#a4dbbb", "#f7ca89"
SPEAKER_MIB = math.ceil(sum(size for _, size, _ in SPEAKER_FILES) / MIB)
GROUPS = (
    "Программа и инструменты для аудио",
    "Движок распознавания · CPU и NVIDIA",
    "Шесть моделей Whisper",
    "Таймкоды · русский и английский",
)
GUIDE_STAGES = ("Регистрация", "Доступ к Community-1", "Доступ выдан", "Создание и вставка токена")
GUIDE_COLORS = {"granted": "#9de0b0", "accent": "#9ac0ff"}
GUIDE_LABEL = "Пошаговая инструкция со скриншотами"


def _disk_size(amount):
    return transfer_size(amount, overall=True)


def _installed_size(amount):
    if amount is None:
        return "—"
    return f"≈ {_disk_size(amount)}"


def _download_eta(seconds):
    if seconds < 60:
        return "До конца загрузки меньше минуты"
    hours, minutes = divmod(math.ceil(seconds / 60), 60)
    if hours:
        duration = f"{hours} ч" + (f" {minutes} мин" if minutes else "")
    else:
        duration = f"{minutes} мин"
    return f"До конца загрузки около {duration}"


def _brief_failure(message):
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    if len(message) <= 400 and len(lines) <= 3:
        return message
    if not lines:
        return ""
    reason = next((line for line in reversed(lines) if line.startswith("ERROR:")), lines[-1])
    summary = [lines[0]]
    if reason != lines[0]:
        summary.append(reason)
    return "\n".join(part if len(part) <= 180 else part[:179] + "…" for part in summary)


def _group(key):
    if key.startswith("runtime"):
        return 1
    if key.startswith("asr-"):
        return 2
    if key.startswith("align-"):
        return 3
    return 0


def _text(parent, value="", *, color=FG, size=10, bold=False, bg=BG, wrap=None):
    return tk.Label(parent, text=value, fg=color, bg=bg, anchor="w", justify="left",
                    font=("Segoe UI", size, "bold" if bold else "normal"),
                    wraplength=wrap or 0, borderwidth=0, highlightthickness=0)


def _card(parent):
    return tk.Frame(parent, bg=WELL, highlightbackground=STROKE, highlightthickness=1,
                    padx=14, pady=8)


class Interrupted(engine.SetupError):
    """Request a durable pause at the next safe progress callback."""


class SetupWizard:
    def __init__(self, win, media, catalog):
        self.win, self.media, self.catalog = win, media, catalog
        self.events = queue.Queue()
        self.interrupt = threading.Event()
        self.busy = False
        self.closing = False
        self.alive = True
        self.estimate_request = 0
        self.estimate_timer = None
        self.estimate = None
        self.estimated_target = None
        self.folder_selected = False
        self.unfinished_target = None
        self.session = engine.InstallSession()
        self.active_group = 0
        self.download_snapshot = None
        self.diagnostic = []
        self.target = None
        self.path = tk.StringVar(win, value=str(
            (Path("D:/") if Path("D:/").is_dir() else Path.home()) / "Stenograff"))
        self.token = tk.StringVar(win)
        self.desktop_shortcut = tk.BooleanVar(win, value=False)
        self.secret_state = "empty"
        self.skip_requested = False
        self._layout()
        self.folder()
        self.path.trace_add("write", self._schedule_estimate)
        self.token.trace_add("write", self._token_changed)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_timer = self.win.after(70, self._poll)

    def _layout(self):
        win = self.win
        win.title("Stenograff · Установка")
        win.configure(bg=BG)
        width = min(880, win.winfo_screenwidth() - 32)
        height = min(700, win.winfo_screenheight() - 84)
        win.geometry(f"{width}x{height}")
        win.minsize(min(590, width), min(390, height))
        icon = engine.bundle_dir() / "assets" / "app.ico"
        if icon.is_file():
            try:
                win.iconbitmap(str(icon))
            except tk.TclError:
                pass
        if os.name == "nt":
            # Windows 11 can colour its native, resizable title bar. Older Windows ignores it.
            win.update_idletasks()
            color = ctypes.c_uint32(0x008C7E26)
            try:
                parent = ctypes.windll.user32.GetParent
                parent.argtypes = [ctypes.c_void_p]
                parent.restype = ctypes.c_void_p
                hwnd = parent(win.winfo_id())
                ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    ctypes.c_void_p(hwnd), 35, ctypes.byref(color), ctypes.sizeof(color))
            except (OSError, AttributeError):
                pass
        style = ttk.Style(win)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 7), background="#323446",
                        foreground=FG, bordercolor=STROKE, darkcolor=STROKE, lightcolor=STROKE)
        style.map("TButton", background=[("active", "#41465c")], foreground=[("disabled", "#9399ad")])
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), background=ACCENT,
                        foreground="#172138", bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT)
        style.map("Primary.TButton", background=[("disabled", "#36394b"), ("active", "#c5d8ff")],
                  foreground=[("disabled", "#a9afc0")])
        style.configure("TEntry", padding=7, foreground=FG, fieldbackground="#191a29",
                        insertcolor=FG, bordercolor=STROKE)
        style.configure("Finish.TCheckbutton", font=("Segoe UI", 10), background=BG, foreground=FG)
        style.map("Finish.TCheckbutton", background=[("active", BG)], foreground=[("disabled", MUTED)])
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor="#3d4055",
                        borderwidth=0, thickness=7)
        style.configure("Overall.Horizontal.TProgressbar", thickness=11)
        self.footer = tk.Frame(win, bg=BG, padx=22, pady=12)
        self.footer.pack(fill="x", side="bottom")
        self.primary = ttk.Button(self.footer, style="Primary.TButton")
        self.primary.pack(side="right")
        self.secondary = ttk.Button(self.footer)
        self.secondary.pack(side="right", padx=(0, 9))
        tk.Frame(win, bg=STROKE, height=1).pack(fill="x", side="bottom")

        # A fixed footer keeps the action reachable on small screens / at high DPI.
        area = tk.Frame(win, bg=BG)
        area.pack(fill="both", expand=True)
        self.viewport = tk.Canvas(area, bg=BG, bd=0, highlightthickness=0)
        scrollbar = ttk.Scrollbar(area, orient="vertical", command=self.viewport.yview)
        self.viewport.configure(yscrollcommand=scrollbar.set)
        self.viewport.pack(side="left", fill="both", expand=True)
        def resize(_=None):
            self.viewport.configure(scrollregion=self.viewport.bbox("all"))
            if self.content.winfo_reqheight() > self.viewport.winfo_height():
                scrollbar.pack(side="right", fill="y")
            else:
                scrollbar.pack_forget()
        self.content = tk.Frame(self.viewport, bg=BG, padx=24, pady=19)
        item = self.viewport.create_window((0, 0), window=self.content, anchor="nw")
        self.viewport.bind("<Configure>", lambda event: (
            self.viewport.itemconfigure(item, width=event.width), resize()))
        self.content.bind("<Configure>", resize)
        win.bind("<MouseWheel>", lambda e: self.viewport.yview_scroll(-int(e.delta / 120), "units")
                 if self.content.winfo_reqheight() > self.viewport.winfo_height() else None)

    def _screen(self, name, crumb, title, lead):
        self.screen = name
        for w in self.content.winfo_children():
            w.destroy()
        self.viewport.yview_moveto(0)
        _text(self.content, f"Установка Stenograff   /   {crumb}", color=MUTED).pack(fill="x", pady=(0, 11))
        self.title = _text(self.content, title, size=20, bold=True)
        self.title.pack(fill="x")
        self.lead = _text(self.content, lead, size=11, color=MUTED, wrap=670)
        self.lead.pack(fill="x", pady=(3, 17))

    def actions(self, secondary, on_secondary, primary, on_primary, *, enabled=True):
        self.secondary.configure(text=secondary, command=on_secondary, state="normal")
        self.primary.configure(text=primary, command=on_primary, state="normal" if enabled else "disabled")

    def folder(self):
        self._screen("folder", "Папка установки", "Куда установить Stenograff?",
                     "В этой папке будут храниться программа, модели и временные файлы.")
        _text(self.content, "Папка установки", bold=True).pack(fill="x")
        entry = tk.Frame(self.content, bg=BG)
        entry.pack(fill="x", pady=(5, 14))
        self.path_entry = ttk.Entry(entry, textvariable=self.path, font=("Segoe UI", 11))
        self.path_entry.pack(side="left", fill="x", expand=True)
        self.browse_btn = ttk.Button(entry, text="Выбрать место…", command=self._browse)
        self.browse_btn.pack(side="right", padx=(7, 0))
        stats = _card(self.content)
        stats.pack(fill="x")
        stats.columnconfigure(0, weight=1)
        self.values = []
        for i, caption in enumerate(("Предстоит скачать", "Нужно свободно для установки",
                                     "Свободно на диске", "Займёт после установки")):
            label = _text(stats, caption, color=MUTED, bg=WELL)
            label.grid(row=i, column=0, sticky="w", pady=5)
            val = _text(stats, "…", bg=WELL, bold=True)
            val.grid(row=i, column=1, sticky="e")
            self.values.append(val)
            if i == 2:
                self.disk_label = label
        _text(stats, f"Модель спикеров добавит около {SPEAKER_MIB} МиБ при подключении.",
              bg=WELL, color=MUTED, size=9, wrap=400).grid(row=4, column=0, columnspan=2, sticky="w", pady=(3, 5))
        self.space_msg = _text(self.content, color=MUTED, wrap=620)
        self.space_msg.pack(fill="x", pady=(11, 12))
        self.kit_info = _text(self.content,
                              "tiny, base, small, medium, large-v3 и large-v3-turbo. "
                              "Python, FFmpeg и ffprobe встроены в установщик. Модель спикеров можно загрузить после подключения Hugging Face.",
                              color=MUTED, wrap=610)
        self.kit_toggle = ttk.Button(self.content, text="▸  6 моделей Whisper · CPU и NVIDIA · русский и английский",
                                     command=self._toggle_kit)
        self.kit_toggle.pack(anchor="w")
        self._schedule_estimate()

    def _toggle_kit(self):
        if self.kit_info.winfo_manager():
            self.kit_info.pack_forget()
        else:
            self.kit_info.pack(fill="x", padx=12, pady=8)
        prefix = "▾" if self.kit_info.winfo_manager() else "▸"
        self.kit_toggle.configure(text=prefix+"  6 моделей Whisper · CPU и NVIDIA · русский и английский")

    def _browse(self):
        entered = Path(self.path.get().strip())
        initial = Path.home()
        if entered.is_absolute():
            initial = next((parent for parent in entered.parents if parent.is_dir()), initial)
        value = filedialog.askdirectory(parent=self.win, title="Где создать папку Stenograff?",
                                        initialdir=str(initial), mustexist=True)
        if value:
            self.path.set(str(Path(value) / "Stenograff"))

    def _schedule_estimate(self, *path_change):
        if path_change:
            self.folder_selected = True
            self.session.release()
        self.estimate_request += 1
        self.space_pending = True
        self.estimate = None
        self.estimated_target = None
        self.unfinished_target = None
        if self.estimate_timer is not None:
            self.win.after_cancel(self.estimate_timer)
        self.actions("Закрыть", self.close, "Скачать и установить", self.start_install, enabled=False)
        self.space_msg.configure(text="Проверяем свободное место…", fg=MUTED)
        self.estimate_timer = self.win.after(250, self._estimate)

    def _estimate(self):
        self.estimate_timer = None
        request, text = self.estimate_request, self.path.get().strip()
        def work():
            path = None
            can_discard = False
            will_create = False
            try:
                entered = Path(text)
                if not text or not entered.is_absolute() or entered == entered.parent:
                    raise engine.SetupError("Укажите полный путь к отдельной папке программы.")
                path = engine.resolve_install_target(entered)
                can_discard = engine.cleanup_candidate(path, self.catalog)
                data = engine.full_space(path, self.catalog, self.media)
                will_create = not path.exists()
                interrupted_work = data.free < data.needed and engine.has_interrupted_work(path, self.catalog)
            except (OSError, ValueError, engine.SetupError) as exc:
                self.events.put(("space", request, path, None, exc, False, can_discard, False))
            else:
                self.events.put(("space", request, path, data, None, interrupted_work, can_discard, will_create))
        threading.Thread(target=work, daemon=True).start()

    def _show_space(self, request, path, data, err, interrupted_work, can_discard, will_create):
        if self.screen != "folder" or request != self.estimate_request or self.busy:
            return
        self.space_pending = False
        self.unfinished_target = None
        if self.folder_selected and can_discard:
            # Only an explicitly selected, abandoned attempt can be adopted.
            # Recheck the checkpoint under the same lock used by CLI and GUI workers.
            try:
                self.session.lock(engine.windows_long_path(path) / engine.STATE / "install.lock")
                can_discard = engine.cleanup_candidate(path, self.catalog)
                if can_discard:
                    self.unfinished_target = path
                else:
                    self.session.release()
            except (OSError, engine.SetupError) as exc:
                data, err, can_discard, interrupted_work = None, exc, False, False
        self.estimate = data
        self.estimated_target = path
        if self.closing:
            self._cleanup_then_close()
            return
        self.path_entry.state(["!disabled"])
        self.browse_btn.state(["!disabled"])
        drive = Path(self.path.get()).anchor.rstrip("\\/")
        self.disk_label.configure(text="Свободно на диске " + drive)
        for label, amount in zip(self.values[:3], data or (None,) * 3):
            label.configure(text="—" if amount is None else _disk_size(amount), fg=FG)
        self.values[3].configure(text=_installed_size(data.installed if data else None))
        enough = data is not None and data.free >= data.needed
        pending_cancel = isinstance(err, engine.CancellationPending) and can_discard
        if pending_cancel:
            message = "В прошлый раз отмена установки не завершилась. Нажмите «Продолжить», чтобы закончить её."
        elif err:
            message = str(err)
        elif enough:
            message = "Места достаточно для установки."
        elif interrupted_work:
            message = "Мастер освободит место от прерванной распаковки и проверит диск перед продолжением."
        else:
            message = f"Освободите ещё {_disk_size(data.needed - data.free)} или выберите другой диск."
        if path is not None and path != Path(self.path.get().strip()):
            message += f"\nМастер использует папку {path}"
        elif can_discard and not err:
            message += "\nНайдены файлы предыдущей загрузки."
        if will_create and not err:
            message += "\nПапка будет создана после нажатия «Скачать и установить»."
        if self.unfinished_target is not None:
            message += "\nПри закрытии мастера файлы незавершённой установки будут удалены."
        self.values[2].configure(fg=OK if enough else WARN)
        self.space_msg.configure(text=message, fg=OK if enough else WARN)
        if pending_cancel:
            self.actions("Закрыть", self.close, "Продолжить", lambda: self._cancel_install(path))
            return
        start = "Продолжить загрузку" if can_discard or interrupted_work else "Скачать и установить"
        can_start = enough or interrupted_work
        self.actions("Отменить установку" if can_discard else "Закрыть",
                     (lambda: self._confirm_cancel(path)) if can_discard else self.close,
                     start if can_start else "Проверить место снова",
                     (lambda: self.start_install(recover=interrupted_work)) if can_start else self._schedule_estimate)

    def start_install(self, *, recover=False):
        if self.busy or self.estimated_target is None or self.estimate is None:
            return
        if self.screen != "load":
            self.download_snapshot = None
        self.target = self.estimated_target
        self.folder_selected = True
        self.progress_screen()
        def install(report):
            if recover:
                report("Проверяем место перед продолжением…", 0)
                space = engine.recover_space(self.target, self.catalog, self.media, self.session.lock)
                if space.free < space.needed:
                    raise engine.SetupError(f"Освободите ещё {_disk_size(space.needed - space.free)} для установки.")
            return engine.install_full(self.target, self.catalog, self.media, report, self.session.lock)
        self._start_worker("install", install)

    def progress_screen(self):
        self._screen("load", "Загрузка компонентов", "Устанавливаем Stenograff",
                     "На паузе загрузка сохранится. При закрытии мастера файлы незавершённой установки будут удалены.")
        heading = tk.Frame(self.content, bg=BG)
        heading.pack(fill="x")
        _text(heading, "Общая загрузка", size=11, bold=True).pack(side="left")
        self.download_percent = _text(heading, color=ACCENT, bold=True)
        self.download_percent.pack(side="right")
        self.download_bar = ttk.Progressbar(self.content, maximum=100, style="Overall.Horizontal.TProgressbar")
        self.download_bar.pack(fill="x", pady=(5, 3))
        self.download_note = _text(self.content, color=MUTED)
        self.download_note.pack(fill="x", pady=(0, 14))
        self.download_note.bind("<Configure>", lambda event: self.download_note.configure(wraplength=event.width))
        self._show_download("Проверяем сохранённые файлы…")
        _text(self.content, "Компоненты", bold=True).pack(fill="x", pady=(0, 6))
        card = _card(self.content)
        card.pack(fill="x")
        self.statuses, self.bars, self.notes = [], [], []
        self.active_group = 0
        for i, name in enumerate(GROUPS):
            if i:
                tk.Frame(card, bg=STROKE, height=1).pack(fill="x", pady=(5, 0))
            row = tk.Frame(card, bg=WELL)
            row.pack(fill="x", pady=5)
            _text(row, name, bg=WELL, bold=True).pack(side="left")
            status = _text(row, "В очереди", color=MUTED, bg=WELL)
            status.pack(side="right")
            self.statuses.append(status)
            self.bars.append(ttk.Progressbar(card, maximum=100))
            self.notes.append(_text(card, color=MUTED, bg=WELL, wrap=590))
        self.progress_msg = _text(self.content, wrap=630)
        self.progress_msg.pack(fill="x", pady=8)
        self.detail_btn = ttk.Button(self.content, text="▸  Подробности загрузки", command=self._toggle_details)
        self.detail_btn.pack(anchor="w")
        self.detail_label = _text(self.content, size=9, color=MUTED, wrap=620)
        self.show_error_log = False
        self.log_button = ttk.Button(self.content, text="Открыть журнал установки", command=self._open_log)
        self.actions("Приостановить", self.pause, "Идёт установка", lambda: None, enabled=False)

    def _confirm_cancel(self, path):
        if self.busy or not messagebox.askyesno(
                title="Отмена установки",
                message=f"Отменить установку в папке?\n{path}",
                detail="Мастер автоматически удалит файлы этой попытки. Журнал сохранится.",
                icon="warning", default="no", parent=self.win):
            return
        self._cancel_install(path)

    def _cancel_install(self, path):
        if self.busy:
            return
        self.primary.state(["disabled"])
        self.secondary.state(["disabled"])
        if self.screen == "folder":
            self.path_entry.state(["disabled"])
            self.browse_btn.state(["disabled"])
        self.lead.configure(text="Отменяем установку и освобождаем место…", fg=MUTED)
        self._start_worker("cancel", lambda _: engine.discard_failed_install(path, self.catalog, self.session.lock))

    def _cancel_finished(self, kind, value):
        self.target = None
        if kind == "done":
            self.session.release()
        self.diagnostic.clear()
        self.folder()
        if kind == "done":
            message = ("Установка отменена. Её файлы удалены, журнал сохранён."
                       if value else "Незавершённая установка в этой папке не найдена.")
            self.lead.configure(text=message, fg=OK)
        else:
            self.lead.configure(text=f"Не удалось завершить отмену. {value}", fg=WARN)

    def _toggle_details(self):
        if self.detail_label.winfo_manager():
            self.detail_label.pack_forget()
            if not self.show_error_log:
                self.log_button.pack_forget()
            self.detail_btn.configure(text="▸  Подробности загрузки")
        else:
            self.detail_label.configure(text="\n".join(self.diagnostic[-5:]))
            placement = {"before": self.log_button} if self.log_button.winfo_manager() else {}
            self.detail_label.pack(fill="x", pady=5, **placement)
            self.detail_btn.configure(text="▾  Подробности загрузки")
            if (self.target / engine.STATE / "install.log").is_file():
                self.log_button.pack(anchor="w", pady=3)

    def _open_log(self):
        try:
            os.startfile(str(self.target / engine.STATE / "install.log"))
        except OSError as exc:
            self._remember(f"Не удалось открыть журнал. {exc}")

    def _remember(self, message):
        if not self.diagnostic or message != self.diagnostic[-1]:
            self.diagnostic.append(message)
            self.diagnostic = self.diagnostic[-5:]
            if self.detail_label.winfo_manager():
                self.detail_label.configure(text="\n".join(self.diagnostic))

    def _show_download(self, status=""):
        snapshot = self.download_snapshot
        if snapshot is None:
            self.download_percent.configure(text="")
            self.download_bar.configure(value=0)
            self.download_note.configure(text=status)
            return
        percent = snapshot.downloaded * 100 // snapshot.total if snapshot.total else 100
        self.download_percent.configure(text=f"{percent} %")
        self.download_bar.configure(value=percent)
        if snapshot.total:
            amount = f"Получено {transfer_progress(snapshot.downloaded, snapshot.total, overall=True)}"
        else:
            amount = "Все файлы доступны локально"
        if not status:
            if snapshot.downloaded == snapshot.total or snapshot.phase == "local":
                status = "Подготовка файлов на диске"
            elif snapshot.phase == "waiting":
                status = "Ожидаем данные от сервера"
            elif snapshot.eta_seconds is None:
                status = "Оцениваем скорость загрузки…"
            else:
                status = _download_eta(snapshot.eta_seconds)
        self.download_note.configure(text=f"{amount}   ·   {status}")

    def _install_progress(self, label, percent):
        if isinstance(label, engine.DownloadProgress):
            self.download_snapshot = label
            self._show_download("Останавливаем загрузку…" if self.interrupt.is_set() else "")
            return
        if label.startswith("component:"):
            _, key, event = label.split(":", 2)
            group = _group(key)
            self.active_group = group
            if event == "start":
                self.statuses[group].configure(text="Выполняется", fg=ACCENT)
            return
        i = self.active_group
        for j in range(len(GROUPS)):
            self.bars[j].pack_forget()
            self.notes[j].pack_forget()
            if j < i:
                self.statuses[j].configure(text="Готово", fg=OK)
        # Insert status below its own row (before the following separator).
        card = self.bars[i].master
        row = self.statuses[i].master
        following = card.pack_slaves()
        pos = following.index(row) + 1
        placement = {"before": following[pos]} if pos < len(following) else {}
        self.bars[i].configure(value=max(0, min(percent, 100)))
        self.bars[i].pack(fill="x", **placement)
        self.notes[i].configure(text=label)
        self.notes[i].pack(fill="x", **placement)
        self._remember(label)

    def _start_worker(self, name, operation):
        self.busy = True
        self.interrupt.clear()
        def work():
            last = None
            def report(label, percent):
                nonlocal last
                if self.interrupt.is_set():
                    raise Interrupted("Операция приостановлена.")
                if last != (label, percent):
                    self.events.put(("progress", name, label, percent))
                    last = (label, percent)
            if name == "install":
                report.download_progress = lambda snapshot: report(snapshot, 0)
            try:
                result = operation(report)
            except Interrupted:
                self.events.put(("paused", name, None))
            except engine.InstallationInUse as exc:
                self.events.put(("occupied", name, str(exc)))
            except engine.NetworkStall as exc:
                self.events.put(("stalled", name, str(exc)))
            except engine.FatalInstallError as exc:
                self.events.put(("fatal", name, str(exc)))
            except Exception as exc:
                self.events.put(("failed", name, str(exc)))
            else:
                self.events.put(("done", name, result))
        threading.Thread(target=work, daemon=False).start()

    def pause(self):
        if self.busy:
            self.interrupt.set()
            self._show_download("Останавливаем загрузку…")
            self.secondary.state(["disabled"])
            self.progress_msg.configure(text="Завершаем текущую операцию перед паузой…", fg=MUTED)

    def _install_finished(self, kind, value):
        if kind == "done":
            self.target = Path(value)
            self.unfinished_target = None
            self.title.configure(text="Stenograff установлен")
            self.lead.configure(text="Можно перейти к подключению спикеров.")
            self._show_download("Установка завершена")
            self.download_percent.configure(text="100 %")
            self.download_bar.configure(value=100)
            for status, bar, note in zip(self.statuses, self.bars, self.notes):
                status.configure(text="Готово", fg=OK)
                bar.pack_forget()
                note.pack_forget()
            summary = "Файлы программы и моделей проверены."
            if self.estimate is not None and self.estimate.installed is not None:
                summary += f" Установленный комплект занимает {_installed_size(self.estimate.installed)}."
            self.progress_msg.configure(text=summary, fg=OK)
            self.desktop_shortcut.set(False)
            self.shortcut_check = ttk.Checkbutton(self.content, text="Создать ярлык на рабочем столе",
                                                  variable=self.desktop_shortcut, style="Finish.TCheckbutton")
            self.shortcut_check.pack(anchor="w", pady=(10, 0), after=self.progress_msg)
            self.integration_msg = _text(self.content, color=MUTED, wrap=670)
            self.integration_msg.pack(fill="x", pady=(4, 0), after=self.shortcut_check)
            self.windows_registered = engine.complete_windows_registration(self.target, self.catalog.get("version"))
            if not self.windows_registered:
                self.integration_msg.configure(text="Windows пока не добавила Stenograff в список приложений.")
            self.actions("Закрыть", self.close, "Продолжить", self._confirm_finish)
            return
        if kind == "occupied":
            self.unfinished_target = None
            self.title.configure(text="Папка используется")
            self.lead.configure(text=str(value))
            self.actions("Закрыть", self.close, "К выбору папки", self.folder)
            return
        if kind == "stalled":
            title = "Загрузка на паузе"
            lead = "Пять минут без новых данных. Установку можно продолжить в этом окне. При закрытии файлы этой попытки будут удалены."
        elif kind == "paused":
            title = "Установка на паузе"
            lead = "Загрузка сохранится, пока окно открыто. При закрытии мастер удалит файлы этой попытки."
        elif kind == "fatal":
            title = "Установка не завершена"
            lead = "Мастер остановил эту попытку установки."
        else:
            title = "Не удалось завершить установку"
            lead = "Устраните причину и продолжите в этом окне. При закрытии файлы незавершённой установки будут удалены."
        self.title.configure(text=title)
        self.lead.configure(text=lead)
        paused = kind in ("paused", "stalled")
        if kind == "fatal":
            self.download_snapshot = None
        self._show_download("Загрузка приостановлена" if paused else "Установка остановлена")
        self.statuses[self.active_group].configure(text="Пауза" if paused else "Ошибка", fg=WARN)
        message = "Загруженные файлы сохранены." if kind == "paused" else _brief_failure(str(value))
        self.progress_msg.configure(text=message, fg=MUTED if paused else WARN)
        self._remember(message)
        self.show_error_log = not paused
        if (self.show_error_log or self.detail_label.winfo_manager()) and (
                self.target / engine.STATE / "install.log").is_file():
            self.log_button.pack(anchor="w", pady=3)
        if kind == "fatal":
            if not engine.cleanup_candidate(self.target, self.catalog):
                self.unfinished_target = None
            self.actions("Закрыть", self.close, "К выбору папки", self.folder)
        elif self.session.owns(self.target) and engine.cleanup_candidate(self.target, self.catalog):
            self.actions("Отменить установку", lambda: self._confirm_cancel(self.target),
                         "Продолжить загрузку", self.start_install)
        else:
            self.actions("Закрыть", self.close, "Продолжить загрузку", self.start_install)

    def _confirm_finish(self):
        if not self.windows_registered:
            self.windows_registered = engine.complete_windows_registration(self.target, self.catalog.get("version"))
        if not self.desktop_shortcut.get():
            self._open_speakers_after_install()
            return
        self.primary.state(["disabled"])
        self.shortcut_check.state(["disabled"])
        self.integration_msg.configure(text="Создаём ярлык…", fg=MUTED)
        target = self.target
        self._start_worker("desktop_shortcut", lambda _: create_desktop_shortcut(target))

    def _open_speakers_after_install(self):
        self.speakers()
        if not self.windows_registered:
            self.speaker_msg.configure(
                text="Для удаления используйте Uninstall Stenograff.exe в папке установки.", fg=WARN)

    def _desktop_shortcut_finished(self, kind, value):
        if kind == "done":
            self._open_speakers_after_install()
            return
        self.shortcut_check.state(["!disabled"])
        self.primary.state(["!disabled"])
        self._remember(f"Не удалось создать ярлык. {value}")
        self.integration_msg.configure(text="Не удалось создать ярлык. Повторите попытку или снимите флажок.", fg=WARN)

    def speakers(self):
        self._screen("speakers", "Разметка спикеров", "Подключить разметку спикеров",
                     "Транскрибация уже доступна. Для разметки голосов подключите Hugging Face.")
        self.lead.bind("<Configure>", lambda e: self.lead.configure(wraplength=e.width))
        heading = tk.Frame(self.content, bg=BG)
        heading.pack(fill="x")
        _text(heading, "Токен Hugging Face", bold=True).pack(side="left")
        self.token_link = ttk.Button(heading, text="Создать токен Read ↗",
                                     command=lambda: webbrowser.open(engine.TOKENS))
        self.token_link.pack(side="right")
        row = tk.Frame(self.content, bg=BG)
        row.pack(fill="x", pady=(5, 0))
        self.secret = ttk.Entry(row, textvariable=self.token, show="•", font=("Segoe UI", 10))
        self.secret.pack(side="left", fill="x", expand=True)
        self.paste = ttk.Button(row, text="Вставить", command=self._paste_token)
        self.paste.pack(side="right", padx=(8, 0))
        self._bind_token_entry()
        _text(self.content, "Ctrl+V или правый клик по полю → Вставить.",
              color=MUTED, size=9).pack(fill="x", pady=(6, 0))
        self.speaker_msg = _text(self.content, "Токен будет сохранён в папке установки.", color=MUTED, wrap=500)
        self.speaker_msg.pack(fill="x", pady=(5, 9))
        self.speaker_bar = ttk.Progressbar(self.content, maximum=100)
        self._speaker_guide()
        self.actions("Продолжить без спикеров", self.open_app, "Проверить и сохранить", self.connect,
                     enabled=bool(self.token.get().strip()))
        self.secret.focus_set()

    def _speaker_guide(self):
        self.guide_dir = engine.bundle_dir().joinpath("packaging", "hf-guide")
        try:
            pages = json.loads((self.guide_dir / "steps.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pages = None
        self.guide = pages if isinstance(pages, list) else []
        if not self.guide:
            _text(self.content, "Не удалось открыть пошаговую инструкцию. Форма токена доступна по ссылке выше.",
                  color=MUTED, size=9, wrap=500).pack(fill="x")
            return

        self.guide_index = 0
        self.guide_toggle = ttk.Button(self.content, text="▸  " + GUIDE_LABEL, command=self._toggle_guide)
        self.guide_toggle.pack(anchor="w", pady=(2, 0))
        self.guide_panel = _card(self.content)
        bar = tk.Frame(self.guide_panel, bg=WELL)
        bar.pack(fill="x")
        bar.columnconfigure(0, weight=1)
        self.guide_stage = _text(bar, color=MUTED, bg=WELL, size=9)
        self.guide_stage.grid(row=0, column=0, sticky="w")
        nav = tk.Frame(bar, bg=WELL)
        nav.grid(row=0, column=1, sticky="e")
        self.guide_prev = ttk.Button(nav, text="Назад", command=lambda: self.guide_step(self.guide_index - 1))
        self.guide_prev.pack(side="left")
        self.guide_counter = _text(nav, bg=WELL, size=9)
        self.guide_counter.pack(side="left", padx=8)
        self.guide_next = ttk.Button(nav, style="Primary.TButton", command=self._next_guide_step)
        self.guide_next.pack(side="left")

        def reflow(_=None):
            narrow = bar.winfo_width() < self.guide_stage.winfo_reqwidth() + nav.winfo_reqwidth() + 12
            self.guide_stage.grid_configure(columnspan=2 if narrow else 1)
            nav.grid_configure(row=1 if narrow else 0, column=0 if narrow else 1,
                               columnspan=2 if narrow else 1, pady=(5, 0) if narrow else 0)

        bar.bind("<Configure>", reflow)
        nav.bind("<Configure>", reflow)
        self.guide_title = _text(self.guide_panel, bg=WELL, bold=True, size=11)
        self.guide_title.pack(fill="x", pady=(9, 0))
        self.guide_instruction = _text(self.guide_panel, bg=WELL, color=MUTED)
        self.guide_instruction.pack(fill="x", pady=(3, 5))
        for label in (self.guide_title, self.guide_instruction):
            label.bind("<Configure>", lambda e: e.widget.configure(wraplength=e.width))
        self.guide_link = ttk.Button(self.guide_panel)
        self.guide_canvas = tk.Canvas(self.guide_panel, width=1, height=1, bg=WELL, highlightthickness=0)
        self.guide_canvas.pack(fill="x", pady=(4, 0))
        self.guide_canvas.bind("<Configure>", self._draw_guide_image)
        self.guide_original = None
        self.guide_image = None
        self.guide_width = None

    def _toggle_guide(self):
        if self.guide_panel.winfo_manager():
            self.guide_panel.pack_forget()
            self.guide_toggle.configure(text="▸  " + GUIDE_LABEL)
            self.viewport.yview_moveto(0)
            self.guide_toggle.focus_set()
            return
        self.guide_panel.pack(fill="x", after=self.guide_toggle, pady=(6, 0))
        self.guide_toggle.configure(text="▾  " + GUIDE_LABEL)
        self.guide_step(self.guide_index)
        self.guide_panel.after_idle(self._reveal_guide)

    def _reveal_guide(self):
        if self.screen != "speakers" or not self.guide_panel.winfo_manager():
            return
        self.guide_panel.update_idletasks()
        bounds = self.viewport.bbox("all")
        if bounds and bounds[3] > bounds[1]:
            section_top = self.guide_panel.winfo_y() - bounds[1]
            self.viewport.yview_moveto(section_top / (bounds[3] - bounds[1]))

    def _next_guide_step(self):
        if self.guide_index == len(self.guide) - 1:
            self._toggle_guide()
        else:
            self.guide_step(self.guide_index + 1)

    def guide_step(self, active):
        if not 0 <= active < len(self.guide):
            return
        self.guide_index = active
        page = self.guide[active]
        stage = page["stage"]
        self.guide_stage.configure(text=f"{stage}. {GUIDE_STAGES[stage - 1]}")
        self.guide_counter.configure(text=f"{active + 1} из {len(self.guide)}")
        self.guide_prev.configure(state="disabled" if active == 0 else "normal")
        self.guide_next.configure(text="Закрыть инструкцию" if active == len(self.guide) - 1 else "Далее")
        self.guide_title.configure(text=page["title"])
        self.guide_instruction.configure(text=page["instruction"])
        if page.get("link"):
            label, address = page["link"]
            self.guide_link.configure(text=label, command=lambda: webbrowser.open(address))
            self.guide_link.pack(anchor="w", before=self.guide_canvas, pady=(0, 3))
        else:
            self.guide_link.pack_forget()
        image_path = self.guide_dir / page["image"]
        try:
            self.guide_original = tk.PhotoImage(master=self.win, file=str(image_path))
        except tk.TclError:
            self.guide_original = None
        self.guide_factor = None
        self.guide_width = None
        self._draw_guide_image()

    def _draw_guide_image(self, event=None):
        width = event.width if event else self.guide_canvas.winfo_width()
        if width <= 4 or width == self.guide_width or not self.guide_panel.winfo_manager():
            return
        self.guide_width = width
        self.guide_canvas.delete("all")
        if self.guide_original is None:
            self.guide_canvas.configure(height=34)
            self.guide_canvas.create_text(4, 17, text="Скриншот недоступен. Следуйте подсказке выше.",
                                          anchor="w", fill=MUTED)
            return
        factor = max(1, math.ceil(self.guide_original.width() / (width - 4)))
        if factor != self.guide_factor:
            self.guide_image = self.guide_original if factor == 1 else self.guide_original.subsample(factor)
            self.guide_factor = factor
        w, h = self.guide_image.width(), self.guide_image.height()
        left = (width - w) // 2
        self.guide_canvas.configure(height=h + 4)
        self.guide_canvas.create_image(left, 2, anchor="nw", image=self.guide_image)
        page = self.guide[self.guide_index]
        if page.get("mark"):
            x, y, mark_w, mark_h = page["mark"]
            self.guide_canvas.create_rectangle(left + w * x / 100, 2 + h * y / 100,
                                               left + w * (x + mark_w) / 100, 2 + h * (y + mark_h) / 100,
                                               outline=GUIDE_COLORS.get(page.get("color"), "#ffd47c"), width=2)

    def _token_changed(self, *_):
        if self.screen == "speakers" and not self.busy and self.secret_state != "ready":
            self.speaker_msg.configure(text="Токен будет сохранён в папке установки.", fg=MUTED)
            self.primary.configure(state="normal" if self.token.get().strip() else "disabled")

    def _bind_token_entry(self):
        self.token_menu = tk.Menu(self.secret, tearoff=False)
        self.token_menu.add_command(label="Вставить", accelerator="Ctrl+V", command=self._paste_token)
        self.secret.bind("<Button-3>", self._show_token_menu)
        self.secret.bind("<Control-KeyPress>", self._token_shortcut)
        self.secret.bind("<<Paste>>", self._token_paste_event)

    def _token_shortcut(self, event):
        # Windows reports the physical V as VK_V even with a non-Latin layout.
        if event.keysym.lower() in ("v", "cyrillic_em", "м") or (os.name == "nt" and event.keycode == 0x56):
            return self._token_paste_event(event)

    def _token_paste_event(self, _event):
        self._paste_token()
        return "break"

    def _show_token_menu(self, event):
        if self.secret.instate(["!disabled", "!readonly"]):
            self.secret.focus_set()
            if not self.secret.selection_present():
                self.secret.icursor(f"@{event.x}")
            try:
                self.token_menu.tk_popup(event.x_root, event.y_root)
            finally:
                self.token_menu.grab_release()
        return "break"

    def _paste_token(self):
        if not self.secret.instate(["!disabled", "!readonly"]):
            return
        try:
            value = self.win.clipboard_get().strip()
        except tk.TclError:
            value = ""
        if not value:
            self.speaker_msg.configure(text="Скопируйте токен в Hugging Face, затем вставьте его в поле.", fg=WARN)
            return
        if self.secret.selection_present():
            index = self.secret.index("sel.first")
            self.secret.delete("sel.first", "sel.last")
        else:
            index = self.secret.index("insert")
        self.secret.insert(index, value)
        self.secret.icursor(index + len(value))
        self.secret.focus_set()

    def connect(self):
        token = self.token.get().strip()
        if self.busy or not token:
            return
        self.secret_state = "checking"
        self.secret.state(["disabled"])
        self.paste.state(["disabled"])
        self.primary.state(["disabled"])
        self.skip_requested = False
        self.secondary.configure(command=self._skip_speakers)
        self.speaker_msg.configure(text="Проверяем доступ к Community-1…", fg=MUTED)
        def operation(notify):
            try:
                return engine.connect_speakers(self.target, token, notify, self.session.lock)
            except (Interrupted, engine.InstallationInUse):
                raise
            except Exception as exc:
                raise engine.SetupError(str(exc).replace(token, "•••")) from None
        self._start_worker("speakers", operation)

    def _skip_speakers(self):
        self.skip_requested = True
        self.interrupt.set()
        self.secondary.state(["disabled"])
        self.speaker_msg.configure(text="Завершаем текущую операцию и открываем Stenograff…", fg=MUTED)

    def _speaker_progress(self, label, percent):
        if label.startswith("component:") or "подтвержд" in label.lower() or "загруж" in label.lower():
            self.secret_state = "downloading"
            self.title.configure(text="Загружаем модель спикеров")
            self.lead.configure(text="Доступ подтверждён. Загружаем Community-1 в папку установки.")
            self.speaker_bar.pack(fill="x", after=self.speaker_msg)
        if not label.startswith("component:"):
            self.speaker_msg.configure(text=label, fg=MUTED)
        self.speaker_bar.configure(value=max(0, min(percent, 100)))

    def _speaker_finished(self, kind, value):
        self.speaker_bar.pack_forget()
        if kind == "done":
            self.secret_state = "ready"
        if self.skip_requested:
            self.skip_requested = False
            self.secret.state(["!disabled"])
            self.paste.state(["!disabled"])
            self.actions("Открыть Stenograff", self.open_app, "Проверить и сохранить", self.connect)
            self.open_app()
            return
        if kind == "done":
            self.token.set("")
            self.title.configure(text="Разметка спикеров готова")
            self.lead.configure(text="Модель спикеров установлена. Можно добавить первую запись.")
            self.speaker_msg.configure(text="Доступ подтверждён. Настройки сохранены.", fg=OK)
            self.actions("Закрыть", self.close, "Открыть Stenograff", self.open_app)
        else:
            self.secret_state = "empty" if kind == "occupied" else "error"
            self.secret.state(["!disabled"])
            self.paste.state(["!disabled"])
            self.title.configure(text="Подключить разметку спикеров")
            self.lead.configure(text="Можно повторить подключение или продолжить с текстом.")
            self.speaker_msg.configure(text=str(value), fg=WARN)
            self.actions("Продолжить без спикеров", self.open_app, "Проверить и сохранить", self.connect)

    def _poll(self):
        self.poll_timer = None
        for _ in range(160):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            kind, name, *args = event
            if kind == "space":
                self._show_space(name, *args)
            elif kind == "progress":
                if not self.closing:
                    (self._install_progress if name == "install" else self._speaker_progress)(*args)
            else:
                self.busy = False
                if name == "install" and kind != "done" and self.session.owns(self.target):
                    self.unfinished_target = self.target
                if self.closing:
                    self._worker_stopped_for_close(name, kind, args[0])
                elif name == "cancel":
                    self._cancel_finished(kind, args[0])
                elif name == "install":
                    self._install_finished(kind, args[0])
                elif name == "desktop_shortcut":
                    self._desktop_shortcut_finished(kind, args[0])
                elif name == "discard_speakers" and kind == "done":
                    self.secret_state = "empty"
                    self.secret.state(["!disabled"])
                    self.paste.state(["!disabled"])
                    self.actions("Продолжить без спикеров", self.open_app, "Проверить и сохранить", self.connect,
                                 enabled=bool(self.token.get().strip()))
                    self.open_app()
                else:
                    self._speaker_finished(kind, args[0])
            if not self.alive:
                return
        if self.alive:
            self.poll_timer = self.win.after(70, self._poll)

    def open_app(self):
        if self.session.owns(self.target) and self.secret_state in ("checking", "downloading", "error"):
            self._discard_speakers()
            return
        try:
            engine.launch_installed(self.target)
        except OSError as exc:
            self.speaker_msg.configure(text=f"Не удалось открыть Stenograff. {exc}", fg=WARN)
        else:
            self.close()

    def _discard_speakers(self):
        self.primary.state(["disabled"])
        self.secondary.state(["disabled"])
        self.lead.configure(text="Удаляем файлы незавершённой загрузки модели спикеров…")
        self._start_worker("discard_speakers", lambda _: engine.discard_unfinished_speakers(
            self.target, self.session.lock))

    def _worker_stopped_for_close(self, name, kind, result):
        if kind == "occupied":
            self._finish_close()
        elif name in ("cancel", "discard_speakers") and kind != "done":
            self.closing = False
            self._screen("close_error", "Закрытие мастера", "Не удалось убрать файлы установки",
                         f"{self.unfinished_target or self.target}\n{result}")
            self.actions("Закрыть без очистки", self._finish_close, "Повторить очистку", self.close)
        elif name in ("install", "speakers") and kind != "done":
            if kind == "fatal" and name == "install" and not engine.cleanup_candidate(self.target, self.catalog):
                self.unfinished_target = None
            self._cleanup_then_close()
        else:
            self._finish_close()

    def close(self):
        if self.closing or not self.alive:
            return
        self.closing = True
        self.primary.state(["disabled"])
        self.secondary.state(["disabled"])
        if self.screen == "folder":
            self.path_entry.state(["disabled"])
            self.browse_btn.state(["disabled"])
        if self.busy:
            self.interrupt.set()
            self.lead.configure(text="Закрываем мастер после текущей операции…")
        elif self.screen == "folder" and self.folder_selected and self.space_pending:
            # Only the estimate for the path currently in the entry may select a cleanup target.
            self.lead.configure(text="Проверяем выбранную папку перед закрытием…")
        else:
            self._cleanup_then_close()

    def _cleanup_then_close(self):
        if self.unfinished_target is not None:
            self._cancel_install(self.unfinished_target)
        elif self.session.owns(self.target) and self.secret_state in ("checking", "downloading", "error"):
            self._discard_speakers()
        else:
            self._finish_close()

    def _finish_close(self):
        if self.poll_timer is not None:
            self.win.after_cancel(self.poll_timer)
            self.poll_timer = None
        if self.estimate_timer is not None:
            self.win.after_cancel(self.estimate_timer)
            self.estimate_timer = None
        self.alive = False
        self.session.release()
        self.win.destroy()


def run(media, catalog):
    win = tk.Tk()
    SetupWizard(win, media, catalog)
    win.mainloop()
