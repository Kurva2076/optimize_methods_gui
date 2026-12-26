"""Объединение прогнозов пяти моделей и просмотр результата в общей 3D-сцене."""

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QWidget,
)

from compare_scene import METHODS
from fuse_scene import TARGETS, find_runs, validate_priority
from hpo_core.data import TARGET_TITLES
from point_cloud_canvas import PointCloudCanvas
from point_cloud_data import load_point_cloud
from point_cloud_viewer import PointCloudViewerDialog
from resources import BASE_DIR, ML_DIR
from screens.studio import StudioPage, panel, title_label
from studio_index import LatestRead
from studio_widgets import open_in_file_manager

BUILTIN = BASE_DIR / "assets" / "fusion"
NAMES = dict(METHODS)
SHORT = {**TARGET_TITLES, "noise": "Шум"}
METHOD_HINTS = {
    "hierarchy": "Побеждает первый сверху класс, прошедший свой порог.",
    "roofs": "Если первыми идут здание или растительность и оба прошли порог, сравнивается их запас.",
    "margin": "Побеждает максимальный относительный запас над порогом. Порядок не влияет.",
    "compare": "Сравнение с разметкой исходной сцены по IoU, F1 и числу ошибок.",
}


def button(text, slot, primary=False):
    widget = QPushButton(text)
    widget.setObjectName("primaryButton" if primary else "secondaryButton")
    widget.clicked.connect(slot)
    return widget


def combo():
    widget = QComboBox()
    widget.setMinimumWidth(80)
    widget.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    return widget


def note(text=""):
    label = QLabel(text)
    label.setObjectName("mutedText")
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setMinimumWidth(1)
    return label


class FusionPage(StudioPage):
    def __init__(self, context):
        super().__init__(context)
        self.process = None
        self.output = None
        self.project = None
        self.reference = None
        self.models = BUILTIN
        self.add_header(
            "Объединение моделей",
            "Одна сцена · пять моделей PointNet++ · итоговая классификация",
        )
        body = QHBoxLayout()
        body.setSpacing(12)
        self.root.addLayout(body, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget { background: transparent; }"
        )
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setMinimumWidth(397)
        scroll.setMaximumWidth(437)
        self.controls, form = panel()
        form.setSpacing(6)
        form.setContentsMargins(14, 12, 14, 12)
        self.controls.setProperty("compact", True)
        scroll.setWidget(self.controls)
        body.addWidget(scroll, 2)
        form.addWidget(title_label("Исходные данные"))
        self.source = combo()
        self.source.setPlaceholderText("Сцена или файл вероятностей")
        row = QHBoxLayout()
        row.addWidget(self.source, 1)
        row.addWidget(button("Обзор…", self.choose_source))
        form.addLayout(row)
        self.model_row = QWidget()
        row = QHBoxLayout(self.model_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.model_label = note("Встроенные модели · 5 классов")
        row.addWidget(self.model_label, 1)
        row.addWidget(button("Папка моделей", self.choose_models))
        self.builtin = button("Встроенные", lambda: self.use_models(BUILTIN))
        self.builtin.hide()
        row.addWidget(self.builtin)
        form.addWidget(self.model_row)
        self.method = combo()
        for key, name in (*METHODS, ("compare", "Все три с разметкой")):
            self.method.addItem(name, key)
        form.addWidget(self.method)
        self.hint = note()
        form.addWidget(self.hint)
        self.ref_button = button("Разметка исходной сцены", self.choose_reference)
        form.addWidget(self.ref_button)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(5)
        self.grid.setVerticalSpacing(3)
        self.grid.addWidget(title_label("Приоритет"), 0, 0)
        self.grid.addWidget(note("Порог"), 0, 1)
        self.grid.setColumnStretch(0, 1)
        self.labels, self.spins, self.arrows = [], [], []
        for i in range(len(TARGETS)):
            label = QLabel()
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(0, 0.999)
            spin.setSingleStep(0.01)
            self.labels.append(label)
            self.spins.append(spin)
            self.grid.addWidget(label, i + 1, 0)
            self.grid.addWidget(spin, i + 1, 1)
            for col, delta, icon in ((2, -1, "↑"), (3, 1, "↓")):
                arrow = button(icon, lambda _, n=i, d=delta: self.move_priority(n, d))
                arrow.setFixedWidth(37)
                self.arrows.append((arrow, i, delta))
                self.grid.addWidget(arrow, i + 1, col)
        form.addLayout(self.grid)
        row = QHBoxLayout()
        row.addWidget(button("Сбросить", self.reset_settings))
        row.addWidget(button("Сохранить для сцены", self.save_settings))
        form.addLayout(row)
        form.addStretch(1)
        self.run_button = button("Объединить модели", self.run, True)
        form.addWidget(self.run_button)

        preview, layout = panel()
        body.addWidget(preview, 3)
        row = QHBoxLayout()
        self.result_title = title_label("Результат")
        row.addWidget(self.result_title, 1)
        preview.setProperty("compact", True)
        self.view_method = combo()
        row.addWidget(self.view_method, 2)
        self.open_3d = button("Открыть в 3D", self.show_viewer)
        row.addWidget(self.open_3d)
        layout.addLayout(row)
        self.canvas = PointCloudCanvas()
        self.canvas.setMinimumSize(320, 220)
        layout.addWidget(self.canvas, 1)
        self.metrics = note()
        layout.addWidget(self.metrics)
        self.status = note("Выберите сцену и нажмите «Объединить модели».")
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.reuse = button("Пересчитать по вероятностям", self.recalculate)
        self.folder = button(
            "Папка результатов", lambda: open_in_file_manager(self.output)
        )
        row.addWidget(self.reuse)
        row.addWidget(self.folder)
        layout.addLayout(row)
        self.source.currentIndexChanged.connect(self.source_changed)
        self.method.currentIndexChanged.connect(self.change_method)
        self.view_method.currentIndexChanged.connect(self.show_output)
        self._preview = LatestRead(self)
        self._preview.ready.connect(self._show_cloud)
        self._preview.failed.connect(self._preview_error)
        self._datasets = None
        context.index.changed.connect(self._display_index)
        self.refresh()

    def refresh(self):
        self.context.index.refresh()
        self._display_index()

    def _display_index(self):
        if self.process is not None:
            return
        same_project = self.project == self.context.project_root
        snapshot = self.context.index.snapshot
        if same_project and self._datasets == snapshot.datasets:
            return
        current = self.source.currentData() if same_project else None
        old_scene = self._indexed_scene(current)
        self._datasets = snapshot.datasets
        self.project = self.context.project_root
        self.source.blockSignals(True)
        self.source.clear()
        for dataset in self._datasets:
            for scene in dataset.scenes:
                self.source.addItem(
                    f"{dataset.path.name} / {scene.path.name}", str(scene.path)
                )
        index = self.source.findData(current) if current else -1
        # Сохраняем вручную открытый NPZ/NPY, но не удалённую из проекта сцену.
        if current and index < 0 and old_scene is None and Path(current).is_file():
            self.source.addItem(Path(current).name, current)
            index = self.source.count() - 1
        self.source.setCurrentIndex(max(0, index))
        self.source.blockSignals(False)
        if not current or self.source.currentData() != current or old_scene != self._indexed_scene(current):
            self.source_changed()

    def _indexed_scene(self, path):
        if path:
            target = Path(path)
            return next((s for d in self._datasets or () for s in d.scenes if s.path == target), None)
        return None

    def choose_source(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "Сцена или вероятности", "", "NumPy (*.npy *.npz)"
        )
        if name:
            self.select_source(Path(name))

    def select_source(self, path):
        idx = self.source.findData(str(path))
        if idx < 0:
            self.source.addItem(f"{path.parent.name} / {path.name}", str(path))
            idx = self.source.count() - 1
        self.source.setCurrentIndex(idx)

    def choose_models(self):
        directory = QFileDialog.getExistingDirectory(self, "Папка с пятью моделями")
        if directory:
            self.use_models(Path(directory))

    def use_models(self, directory):
        try:
            find_runs(directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.status.setText(f"Проверьте папку моделей. {error}")
            return
        self.models = directory
        self.builtin.setVisible(directory != BUILTIN)
        self.model_label.setText(
            "Встроенные модели · 5 классов" if directory == BUILTIN else directory.name
        )
        self.model_label.setToolTip(str(directory))
        self.source_changed()

    def choose_reference(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "Эталон с теми же XYZ в том же порядке", "", "NumPy (*.npy)"
        )
        if name:
            self.reference = Path(name)
            self.change_method()

    def change_method(self):
        key = self.method.currentData()
        self.hint.setText(METHOD_HINTS[key])
        self.ref_button.setVisible(key == "compare")
        ref = self.reference.name if self.reference else "выбрать…"
        self.ref_button.setText(
            "Разметка: "
            + self.ref_button.fontMetrics().elidedText(
                ref, Qt.TextElideMode.ElideMiddle, 215
            )
        )
        self.ref_button.setToolTip(str(self.reference or ""))
        for arrow, i, delta in self.arrows:
            arrow.setEnabled(key != "margin" and 0 <= i + delta < len(TARGETS))

    def source_changed(self):
        self.clear_output()
        self.reference = None
        self.run_button.setEnabled(False)
        self.source.setToolTip(self.source.currentData() or "")
        self.status.setText("Выберите сцену или сохранённые вероятности (.npz).")
        self.model_row.show()
        self.default_priority = TARGETS
        self.defaults = dict.fromkeys(TARGETS, 0.5)
        self.reset_settings()
        if not self.source.currentData():
            return
        path = Path(self.source.currentData())
        cached = path.suffix.lower() == ".npz"
        self.model_row.setVisible(not cached)
        self.run_button.setText(
            "Пересчитать без нейросетей" if cached else "Объединить модели"
        )
        self.reuse.setVisible(not cached)
        try:
            if cached:
                with np.load(path, allow_pickle=False) as data:
                    if (
                        tuple(data["targets"]) != TARGETS
                        or "xyz" not in data
                        or "probabilities" not in data
                    ):
                        raise ValueError(
                            "Нужны вероятности пяти моделей и координаты XYZ."
                        )
                    self.default_priority = validate_priority(
                        tuple(data.get("priority", TARGETS))
                    )
                    self.defaults = dict(
                        zip(TARGETS, map(float, data["thresholds"]), strict=True)
                    )
                    original = Path(str(data["source"]))
                    self.reference = original if original.is_file() else None
            else:
                self.reference = path
                runs = find_runs(self.models)
                self.defaults = {
                    k: float(info.get("threshold", 0.5))
                    for k, (_, info) in runs.items()
                }
            self.reset_settings()
            saved = self.context.settings.value(self.settings_key(), "", type=str)
            if saved:
                params = json.loads(saved)
                self.set_priority(
                    validate_priority(params["priority"]), params["thresholds"]
                )
        except (
            KeyError,
            ValueError,
            TypeError,
            OSError,
            EOFError,
            BadZipFile,
        ) as error:
            self.status.setText(f"Не удалось прочитать данные. {error}")
            return
        self.run_button.setEnabled(True)
        self.status.setText(
            "Можно менять приоритеты и пороги без повторного запуска моделей."
            if cached
            else "Настройки будут сохранены при запуске."
        )
        self.change_method()

    def settings_key(self):
        source = self.source.currentData()
        models = "builtin" if self.models == BUILTIN else str(self.models)
        key = hashlib.sha256(f"{source}|{models}".encode()).hexdigest()
        return f"fusion/{key}"

    def save_settings(self):
        if self.source.currentData():
            params = {"priority": self.priority, "thresholds": self.thresholds()}
            self.context.settings.setValue(self.settings_key(), json.dumps(params))
            self.status.setText("Приоритеты и пороги сохранены для этой сцены.")

    def reset_settings(self):
        self.set_priority(self.default_priority, self.defaults)
        self.change_method()

    def thresholds(self):
        return {key: spin.value() for key, spin in zip(self.priority, self.spins)}

    def set_priority(self, priority, values):
        self.priority = list(priority)
        for i, key in enumerate(priority):
            self.labels[i].setText(f"{i + 1}.  {SHORT[key]}")
            self.spins[i].setValue(values[key])
            self.spins[i].setAccessibleName(f"Порог: {SHORT[key]}")
        for arrow, i, delta in self.arrows:
            arrow.setAccessibleName(
                SHORT[priority[i]] + (" выше" if delta < 0 else " ниже")
            )

    def move_priority(self, i, delta):
        order = self.priority.copy()
        order[i], order[i + delta] = order[i + delta], order[i]
        self.set_priority(order, self.thresholds())

    def clear_output(self):
        self._preview.cancel()
        self.output = None
        self.result_title.setText("Результат")
        self.view_method.clear()
        self.view_method.hide()
        self.canvas.clear_cloud()
        self.metrics.clear()
        for widget in (self.reuse, self.folder, self.open_3d):
            widget.setEnabled(False)

    def recalculate(self):
        cached = self.output / "result.npz"
        priority, thresholds, reference = (
            self.priority,
            self.thresholds(),
            self.reference,
        )
        self.select_source(cached)
        self.set_priority(priority, thresholds)
        self.reference = reference
        self.change_method()
        self.run()

    def run(self):
        root = self.context.project_root
        python = self.context.python_executable()
        if not python or not root:
            self.status.setText("Подготовьте Python 3.11 во вкладке «Окружение».")
            return
        path = Path(self.source.currentData())
        key = self.method.currentData()
        if key == "compare" and not self.reference:
            self.status.setText("Выберите файл исходной разметки.")
            return
        output = root / "fusion_results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        try:
            output.mkdir(parents=True)
            params = output / "thresholds.json"
            params.write_text(json.dumps(self.thresholds()), encoding="utf-8")
        except OSError as error:
            self.status.setText(f"Ошибка записи. {error}")
            return
        self.save_settings()
        self.clear_output()
        args = [
            str(ML_DIR / "fuse_scene.py"),
            "--priority",
            *self.priority,
            "--method",
            "hierarchy" if key == "compare" else key,
            "--thresholds",
            str(params),
            "--out",
            str(output / "result.npz"),
            "--classified-scene",
            str(output / "classified.npy"),
        ]
        if path.suffix.lower() == ".npz":
            args.extend(["--from-probs", str(path)])
        else:
            args.extend(["--scene", str(path), "--models", str(self.models)])
        if key == "compare":
            args.extend(["--compare-reference", str(self.reference)])
        self.process = self.context.processes.create(
            "Объединение", str(python), args, root
        )
        self.controls.setEnabled(False)
        self.status.setText("Запуск… Подробности во вкладке Live.")
        self.process.output_received.connect(self.progress)
        self.process.finished.connect(lambda code: self.finished(code, output, key))
        self.process.start()

    def progress(self, text):
        for line in text.splitlines():
            if line.startswith(("Модель ", "патч ", "=== ")):
                self.status.setText(line)

    def finished(self, code, output, key):
        process, self.process = self.process, None
        self.controls.setEnabled(True)
        if self.project != self.context.project_root:
            self.refresh()
            return
        if code or not (output / "result.json").is_file():
            last = (process.log_text().strip() or process.status).splitlines()[-1]
            self.status.setText(f"{last[:165]} · Подробности в Live.")
            return
        self.output = output
        self.folder.setEnabled(True)
        self.reuse.setEnabled(True)
        data = json.loads((output / "result.json").read_text(encoding="utf-8"))
        self.status.setText(
            f"Точек: {data['points']:,}   ·   Конфликтов: {data['conflicts']:,}   ·   "
            f"Без покрытия: {data['counts']['255']:,}".replace(",", " ")
        )
        self.result_title.setText("Результат" if key == "compare" else NAMES[key])
        self.view_method.setVisible(key == "compare")
        for mode, name in METHODS:
            if key == "compare" or mode == key:
                self.view_method.addItem(name, mode)

    def show_output(self):
        key = self.view_method.currentData()
        if not key or not self.output:
            return
        self._preview.cancel()
        self.canvas.clear_cloud()
        self.open_3d.setEnabled(False)
        self.metrics.clear()
        try:
            path = self.output / "classified.npy"
            if (self.output / "comparison.csv").is_file():
                path = self.output / f"classified_{key}.npy"
                with (self.output / "comparison.csv").open(
                    encoding="utf-8-sig"
                ) as stream:
                    rows = [
                        r
                        for r in csv.reader(stream, delimiter=";")
                        if r[0] == NAMES[key]
                    ]
                with (self.output / "errors.csv").open(encoding="utf-8-sig") as stream:
                    total = next(
                        r
                        for r in csv.reader(stream, delimiter=";")
                        if r[0] == NAMES[key]
                    )
                lines = [f"Ошибок: {total[3]} из {total[1]} ({float(total[4]):.2%})"]
                for row in rows:
                    if int(row[2]):
                        lines.append(
                            f"{row[1]}   ·   IoU {float(row[6]):.4f}   ·   F1 {float(row[7]):.4f}"
                        )
                self.metrics.setText("\n".join(lines))
            self._preview.start(lambda: load_point_cloud(path, max_points=250_000))
        except (OSError, ValueError, IndexError, StopIteration, EOFError) as error:
            self.status.setText(f"Не удалось показать результат. {error}")

    def _show_cloud(self, cloud):
        self.canvas.set_cloud(cloud)
        self.canvas.set_point_size(2.4)
        self.preview_path = cloud.path
        self.open_3d.setEnabled(True)

    def _preview_error(self, message):
        self.status.setText(f"Не удалось показать результат. {message}")

    def show_viewer(self):
        viewer = PointCloudViewerDialog(self.preview_path, self)
        viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        viewer.showMaximized()
