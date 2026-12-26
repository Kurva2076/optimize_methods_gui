"""Расширенные экраны аналитики ML Studio.

Модуль не хранит метрики в собственной базе: все числа берутся из
``best.json``, ``trials.csv``, ``metrics.csv``, stdout процессов и
``scenes__*.json``. Это позволяет подменить базовые страницы без изменения
форматов вычислительного ядра.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from datetime import datetime
from html import escape
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QFile, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QPainter,
    QPainterPath,
    QPen,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from hpo_core.data import TARGET_TITLES
from point_cloud_canvas import PointCloudCanvas
from point_cloud_data import PointCloudData, load_point_cloud
from resources import BASE_DIR, ML_DIR
from screens.artifacts import AdvancedArtifactsPage
from screens.studio import StudioPage, panel, title_label
from studio_data import (
    ArtifactInfo,
    DatasetInfo,
    RunInfo,
    scan_runs,
)
from studio_dialogs import LaunchDialog, write_json_exclusive
from studio_index import LatestRead
from studio_processes import ManagedProcess
from studio_widgets import action_icon, open_in_file_manager


def _metric_table(rows: int = 0, columns: int = 0) -> QTableWidget:
    table = QTableWidget(rows, columns)
    table.setShowGrid(False)
    table.setWordWrap(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(32)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.horizontalHeader().setMinimumSectionSize(60)
    if (rows, columns) == (2, 2):
        table.setObjectName('matrix')
        table.setHorizontalHeaderLabels(('Пред. фон', 'Пред. цель'))
        table.setVerticalHeaderLabels(('Ист. фон', 'Ист. цель'))
        table.verticalHeader().setVisible(True)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setMinimumHeight(92)
        table.horizontalHeader().setMinimumSectionSize(54)
        table.setMaximumHeight(130)
    return table


def _metric_item(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    item.setToolTip(text)
    return item


TARGET_CLASS_IDS = {
    'ground': (2,),
    'vegetation': (3, 4, 5),
    'noise': (7, 18),
    'building': (6,),
    'water': (9,),
}

TEST_CLASS_COLORS = {
    1: '#64748B',
    2: '#FF7A45',
    3: '#22C55E',
    4: '#34D399',
    5: '#86EFAC',
    6: '#FF304F',
    7: '#C026D3',
    9: '#00B8F0',
    18: '#E879F9',
}

ERROR_COLORS = {
    1: '#64748B',   # TN
    3: '#22C55E',   # TP
    6: '#FF304F',   # FP
    9: '#00B8F0',   # FN
    7: '#C026D3',   # не покрыто
}


def _legend_html(items: tuple[tuple[str, str], ...]) -> str:
    return ' &nbsp; '.join(
        f'<span style="color:{color}; font-size:18px;">●</span> {title}'
        for title, color in items
    )

LIVE_METRIC_PATTERN = re.compile(
    r'(?:trial\s*[=:]\s*(?P<trial>\d+).*?)?'
    r'(?:epoch\s*[=:]\s*(?P<epoch>\d+).*?)?'
    r'F1\s*[=:]\s*(?P<f1>\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
BASELINE_PATTERN = re.compile(
    r'baseline\s*[=:]\s*(?P<baseline>\d+(?:\.\d+)?)',
    re.IGNORECASE,
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _number(value: Any, *keys: str) -> float | None:
    wanted = {key.casefold() for key in keys}
    if isinstance(value, dict):
        for key, nested in value.items():
            if key.casefold() in wanted and isinstance(nested, (int, float)):
                return float(nested)
        for nested in value.values():
            found = _number(nested, *keys)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _number(nested, *keys)
            if found is not None:
                return found
    return None


def _best_params(run: RunInfo) -> dict[str, Any]:
    params = run.best.get('params') if isinstance(run.best, dict) else None
    if isinstance(params, dict):
        return params
    best_trial = run.best.get('best_trial') if isinstance(run.best, dict) else None
    if isinstance(best_trial, dict) and isinstance(best_trial.get('params'), dict):
        return best_trial['params']
    return {}


def _trial_score(row: dict[str, str]) -> float:
    try:
        return float(row.get('f1', row.get('value', '-inf')))
    except (TypeError, ValueError):
        return -math.inf


def _best_trial(run: RunInfo) -> dict[str, str] | None:
    complete = [
        row
        for row in run.trials
        if row.get('state', 'COMPLETE').upper() == 'COMPLETE'
        and math.isfinite(_trial_score(row))
    ]
    return max(complete, key=_trial_score, default=None)


def _metrics_path(run: RunInfo) -> Path | None:
    row = _best_trial(run)
    candidates: list[Path] = []
    if row:
        checkpoint = row.get('checkpoint', '')
        if checkpoint:
            path = Path(checkpoint)
            candidates.append((run.path / path).resolve() if not path.is_absolute() else path)
        number = row.get('number', '')
        if number.isdigit():
            candidates.extend(
                (
                    run.path / f'trial_{int(number):04d}' / 'metrics.csv',
                    run.path / f'trial_{int(number)}' / 'metrics.csv',
                )
            )
    checkpoint = run.best.get('checkpoint') if isinstance(run.best, dict) else None
    if isinstance(checkpoint, str) and checkpoint:
        path = Path(checkpoint)
        checkpoint_path = (run.path / path).resolve() if not path.is_absolute() else path
        candidates.append(checkpoint_path.parent / 'metrics.csv')
    candidates.extend(sorted(run.path.glob('trial_*/metrics.csv')))
    for candidate in candidates:
        if candidate.name != 'metrics.csv':
            candidate = candidate.parent / 'metrics.csv'
        if candidate.is_file():
            return candidate
    return None


def _metric_rows(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    try:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))
    except (OSError, csv.Error):
        return []


def _metric_series(path: Path | None, key: str = 'f1') -> list[float]:
    rows = _metric_rows(path)
    values: list[float] = []
    for row in rows:
        try:
            values.append(float(row.get(key, '')))
        except (TypeError, ValueError):
            continue
    return values


def parse_live_metrics(text: str) -> list[dict[str, float | int | None]]:
    """Разобрать только реальные строки метрик из stdout."""
    rows: list[dict[str, float | int | None]] = []
    for line in text.splitlines():
        match = LIVE_METRIC_PATTERN.search(line)
        if not match:
            continue
        baseline_match = BASELINE_PATTERN.search(line)
        rows.append(
            {
                'trial': int(match.group('trial')) if match.group('trial') else None,
                'epoch': int(match.group('epoch')) if match.group('epoch') else None,
                'f1': float(match.group('f1')),
                'baseline': (
                    float(baseline_match.group('baseline')) if baseline_match else None
                ),
            }
        )
    return rows


class SeriesChart(QWidget):
    """Qt-график с осями, несколькими рядами и значениями при наведении."""

    COLORS = ('#356DF3', '#F59E0B', '#10B981', '#E34D59')

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.values: list[float] = []
        self.series: dict[str, list[float]] = {}
        self.x_values: list[float] = []
        self.baseline: float | None = None
        self.empty_message = 'Нет metrics.csv / Live-метрик'
        self._plot_area = QRectF()
        self.setMinimumHeight(210)
        self.setMouseTracking(True)

    def set_values(self, values: list[float], baseline: float | None = None) -> None:
        self.set_series({'Значение': values}, baseline=baseline)

    def set_series(
        self,
        series: dict[str, list[float]],
        *,
        x_values: list[float] | None = None,
        baseline: float | None = None,
        empty_message: str | None = None,
    ) -> None:
        self.series = {
            name: [float(value) for value in values]
            for name, values in series.items()
            if values
        }
        self.values = next(iter(self.series.values()), [])
        maximum_length = max((len(values) for values in self.series.values()), default=0)
        self.x_values = list(x_values or range(1, maximum_length + 1))
        self.baseline = baseline if baseline is None or math.isfinite(baseline) else None
        if empty_message is not None:
            self.empty_message = empty_message
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = QApplication.instance().property('studioTheme') == 'dark'
        background = QColor('#0F192A' if dark else '#F8FAFD')
        grid = QColor('#2C3E59' if dark else '#DCE4EF')
        muted = QColor('#9BAAC0' if dark else '#697386')
        painter.fillRect(self.rect(), background)
        area = QRectF(64, 32, max(10, self.width() - 82), max(10, self.height() - 72))
        self._plot_area = area
        finite_values = [
            value
            for values in self.series.values()
            for value in values
            if math.isfinite(value)
        ]
        if self.baseline is not None:
            finite_values.append(self.baseline)
        if not finite_values:
            painter.setPen(muted)
            painter.drawText(
                QRectF(self.rect()).adjusted(12, 4, -12, -4),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self.empty_message,
            )
            return
        minimum = min(finite_values)
        maximum = max(finite_values)
        if minimum >= 0.0 and maximum <= 1.0:
            minimum, maximum = 0.0, 1.0
        else:
            padding = max((maximum - minimum) * 0.08, abs(maximum) * 0.03, 1e-6)
            minimum = max(0.0, minimum - padding) if minimum >= 0 else minimum - padding
            maximum += padding
        span = max(1e-9, maximum - minimum)

        painter.setPen(QPen(grid, 1))
        for step in range(5):
            y = area.top() + area.height() * step / 4
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(muted)
            value = maximum - span * step / 4
            painter.drawText(QRectF(2, y - 9, 56, 18), Qt.AlignmentFlag.AlignRight, f'{value:.4g}')

        point_count = max((len(values) for values in self.series.values()), default=0)
        tick_count = min(6, point_count)
        if tick_count:
            for tick in range(tick_count):
                index = round(tick * (point_count - 1) / max(1, tick_count - 1))
                x = area.left() + area.width() * index / max(1, point_count - 1)
                painter.setPen(QPen(grid, 1))
                painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
                painter.setPen(muted)
                label = self.x_values[index] if index < len(self.x_values) else index + 1
                painter.drawText(QRectF(x - 26, area.bottom() + 7, 52, 18), Qt.AlignmentFlag.AlignCenter, f'{label:g}')

        def point(index: int, value: float, length: int) -> QPointF:
            x = area.left() + area.width() * index / max(1, length - 1)
            y = area.bottom() - area.height() * (value - minimum) / span
            return QPointF(x, y)

        if self.baseline is not None:
            y = area.bottom() - area.height() * (self.baseline - minimum) / span
            painter.setPen(QPen(QColor('#D08B00'), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
        legend_x = area.left()
        for series_index, (name, values) in enumerate(self.series.items()):
            color = QColor(self.COLORS[series_index % len(self.COLORS)])
            painter.setPen(QPen(color, 2.4))
            path: QPainterPath | None = None
            for index, value in enumerate(values):
                if not math.isfinite(value):
                    path = None
                    continue
                current = point(index, value, len(values))
                if path is None:
                    path = QPainterPath(current)
                else:
                    path.lineTo(current)
                painter.setBrush(color)
                painter.drawEllipse(current, 3.2, 3.2)
            if path is not None:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
            painter.setPen(QPen(color, 3))
            painter.drawLine(QPointF(legend_x, 15), QPointF(legend_x + 18, 15))
            painter.setPen(muted)
            painter.drawText(QRectF(legend_x + 23, 5, 120, 20), name)
            legend_x += 145

    def mouseMoveEvent(self, event) -> None:
        if not self.series or not self._plot_area.contains(event.position()):
            self.setToolTip('')
            return super().mouseMoveEvent(event)
        length = max((len(values) for values in self.series.values()), default=0)
        if length < 1:
            return super().mouseMoveEvent(event)
        fraction = (event.position().x() - self._plot_area.left()) / max(1.0, self._plot_area.width())
        index = max(0, min(length - 1, round(fraction * max(1, length - 1))))
        x = self.x_values[index] if index < len(self.x_values) else index + 1
        lines = [f'Эпоха: {x:g}']
        for name, values in self.series.items():
            if index < len(values) and math.isfinite(values[index]):
                lines.append(f'{name}: {values[index]:.6g}')
        self.setToolTip('\n'.join(lines))
        super().mouseMoveEvent(event)


class AdvancedRunsPage(StudioPage):
    """Прогоны, сравнение, финальный запус и безопасное удаление."""

    def __init__(self, context, parent: QWidget | None = None) -> None:
        super().__init__(context, parent)
        self.runs: list[RunInfo] = []
        self._delete_path: Path | None = None
        refresh = QPushButton('Перечитать runs/')
        refresh.setObjectName('secondaryButton')
        refresh.clicked.connect(self.refresh)
        launch = QPushButton('Новый запуск')
        launch.setObjectName('primaryButton')
        launch.clicked.connect(lambda: LaunchDialog(self.context, parent=self).exec())
        self.add_header(
            'Прогоны',
            'Метрики из best.json, trials.csv и metrics.csv без демо-значений.',
            [refresh, launch],
        )
        content = QHBoxLayout()
        content.setSpacing(12)
        left, left_layout = panel()
        left.setMinimumWidth(214)
        left.setMaximumWidth(350)
        left_layout.addWidget(title_label('Прогоны'))
        hint = QLabel('Ctrl/⌘ + щелчок — сравнить')
        hint.setObjectName('mutedText')
        hint.setWordWrap(True)
        left_layout.addWidget(hint)
        self.run_list = QListWidget()
        self.run_list.setWordWrap(True)
        self.run_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.run_list.itemSelectionChanged.connect(self.show_selection)
        left_layout.addWidget(self.run_list, 1)
        content.addWidget(left, 22)

        center, center_layout = panel()
        center_layout.setSpacing(5)
        center_layout.setContentsMargins(12, 12, 12, 12)
        self.heading = title_label('Прогон не выбран')
        self.heading.setWordWrap(True)
        self.summary = QLabel('')
        self.summary.setProperty('compact', True)
        self.summary.setObjectName('runSummary')
        self.summary.setWordWrap(True)
        center_layout.addWidget(self.heading)
        center_layout.addWidget(self.summary)
        chart_header = QHBoxLayout()
        chart_header.addWidget(title_label('Динамика по эпохам', 'sectionLabel'))
        chart_header.addStretch(1)
        self.chart_selector = QComboBox()
        self.chart_selector.addItems(('Функция потерь', 'IoU', 'F1'))
        self.chart_selector.currentTextChanged.connect(self.update_chart)
        chart_header.addWidget(self.chart_selector)
        center_layout.addLayout(chart_header)
        self.chart = SeriesChart()
        self.chart.setMinimumHeight(144)
        center_layout.addWidget(self.chart, 2)
        self.metrics_table = _metric_table(2, 5)
        self.metrics_table.setHorizontalHeaderLabels(
            ('Выборка', 'IoU', 'F1', 'Precision', 'Recall')
        )
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.metrics_table.setFixedHeight(102)
        self.metrics_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        center_layout.addWidget(self.metrics_table)
        confusion_row = QHBoxLayout()
        train_box, train_layout = panel()
        train_layout.setContentsMargins(8, 5, 8, 5)
        train_layout.setSpacing(3)
        train_layout.addWidget(title_label('Матрица ошибок · обучение', 'sectionLabel'))
        self.train_confusion = _metric_table(2, 2)
        train_layout.addWidget(self.train_confusion)
        val_box, val_layout = panel()
        val_layout.setContentsMargins(8, 5, 8, 5)
        val_layout.setSpacing(3)
        val_layout.addWidget(title_label('Матрица ошибок · валидация', 'sectionLabel'))
        self.val_confusion = _metric_table(2, 2)
        val_layout.addWidget(self.val_confusion)
        confusion_row.addWidget(train_box, 1)
        confusion_row.addWidget(val_box, 1)
        center_layout.addLayout(confusion_row)
        self.table = _metric_table()
        self.table.horizontalHeader().setMinimumSectionSize(84)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        center_layout.addWidget(self.table, 1)
        content.addWidget(center, 54)

        right, right_layout = panel()
        right.setMinimumWidth(224)
        right.setMaximumWidth(370)
        right_layout.addWidget(title_label('Действия'))
        self.params = QPlainTextEdit()
        self.params.setObjectName('jsonPreview')
        self.params.setReadOnly(True)
        right_layout.addWidget(self.params, 1)
        self.note = QPlainTextEdit()
        self.note.setObjectName('commandPreview')
        self.note.setPlaceholderText('Заметка к прогону…')
        self.note.setMaximumHeight(100)
        right_layout.addWidget(self.note)
        save_note = QPushButton('Сохранить заметку')
        save_note.setObjectName('secondaryButton')
        save_note.clicked.connect(self.save_note)
        self.continue_button = QPushButton('Продолжить в форме')
        self.continue_button.setObjectName('secondaryButton')
        self.continue_button.clicked.connect(self.continue_run)
        self.export_button = QPushButton('Параметры в JSON')
        self.export_button.setObjectName('secondaryButton')
        self.export_button.clicked.connect(self.export_params)
        self.final_button = QPushButton('Финальный прогон')
        self.final_button.setObjectName('primaryButton')
        self.final_button.clicked.connect(self.final_run)
        self.folder_button = QPushButton('Открыть папку')
        self.folder_button.setObjectName('secondaryButton')
        self.folder_button.clicked.connect(self.open_folder)
        self.delete_button = QPushButton('Удалить в корзину')
        self.delete_button.setObjectName('dangerButton')
        self.delete_button.clicked.connect(self.delete_run)
        for button, name in (
            (save_note, 'save'),
            (self.continue_button, 'continue'),
            (self.export_button, 'export'),
            (self.final_button, 'start'),
            (self.folder_button, 'folder-open'),
            (self.delete_button, 'trash'),
        ):
            action_icon(button, name, context)
            right_layout.addWidget(button)
        content.addWidget(right, 24)
        self.root.addLayout(content, 1)
        self._displayed_run: RunInfo | None = None
        self.refresh()

    def selected_runs(self) -> list[RunInfo]:
        return [
            self.runs[index.row()]
            for index in self.run_list.selectedIndexes()
            if 0 <= index.row() < len(self.runs)
        ]

    def current_run(self) -> RunInfo | None:
        selected = self.selected_runs()
        return selected[0] if len(selected) == 1 else None

    def refresh(self) -> None:
        selected_paths = {run.path for run in self.selected_runs()}
        roots = self.context.run_directories
        self.runs = [run for folder in roots for run in scan_runs(self.context.project_root, folder)]
        self.run_list.blockSignals(True)
        self.run_list.clear()
        for run in self.runs:
            f1 = f'F1 {run.best_f1:.4f}' if run.best_f1 is not None else 'F1 —'
            complete = sum(row.get('state', '').upper() == 'COMPLETE' for row in run.trials)
            label = run.name if run.path.parent == roots[0] else f'{run.name} · {run.path.parent}'
            item = QListWidgetItem(f'{label}\n{run.status} · {f1}\nTrials: {complete}/{len(run.trials)}')
            item.setToolTip(str(run.path))
            self.run_list.addItem(item)
            if run.path in selected_paths:
                item.setSelected(True)
        self.run_list.blockSignals(False)
        if self.runs and not self.run_list.selectedItems():
            self.run_list.setCurrentRow(0)
        self.show_selection()

    def show_selection(self) -> None:
        runs = self.selected_runs()
        self.table.setVisible(len(runs) > 1 or bool(runs and runs[0].trials))
        enabled = len(runs) == 1
        for button in (
            self.continue_button,
            self.export_button,
            self.folder_button,
            self.delete_button,
        ):
            button.setEnabled(enabled)
        self.final_button.setEnabled(enabled and bool(_best_params(runs[0])) if runs else False)
        if not runs:
            self._displayed_run = None
            self.heading.setText('Прогоны не найдены')
            self.summary.setText('Каталог runs/ пуст или ещё не создан.')
            self.table.setRowCount(0)
            self.chart.set_values([])
            self.params.clear()
            self.note.clear()
            self._clear_run_details()
            return
        if len(runs) > 1:
            self.show_comparison(runs)
            return
        self.show_run(runs[0])

    def show_run(self, run: RunInfo) -> None:
        self._displayed_run = run
        self.chart_selector.setEnabled(True)
        self.heading.setText(run.name)
        f1 = f'{run.best_f1:.4f}' if run.best_f1 is not None else '—'
        iou = f'{run.best_iou:.4f}' if run.best_iou is not None else '—'
        baseline = f'{run.baseline_f1:.4f}' if run.baseline_f1 is not None else '—'
        gap_value = (
            run.best_f1 - run.baseline_f1
            if run.best_f1 is not None and run.baseline_f1 is not None
            else None
        )
        gap = f'{gap_value:+.4f}' if gap_value is not None else '—'
        precision = _number(run.best, 'precision')
        recall = _number(run.best, 'recall')
        self.summary.setText(
            f'Класс: {run.target or "—"} · Признаки: {run.features or "—"} · '
            f'IoU: {iou} · F1: {f1} · Precision: {precision:.4f} · Recall: {recall:.4f} · '
            f'Baseline: {baseline} · Отрыв: {gap}'
            if precision is not None and recall is not None
            else (
                f'Класс: {run.target or "—"} · Признаки: {run.features or "—"} · '
                f'IoU: {iou} · F1: {f1} · Baseline: {baseline} · Отрыв: {gap}'
            )
        )
        columns = [
            key
            for key in ('number', 'state', 'iou', 'f1', 'precision', 'recall', 'seconds')
            if any(key in row for row in run.trials)
        ]
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setRowCount(len(run.trials))
        for row_index, values in enumerate(sorted(run.trials, key=_trial_score, reverse=True)):
            for column, key in enumerate(columns):
                self.table.setItem(row_index, column, _metric_item(values.get(key, '')))
        self._populate_run_metrics(run)
        self.update_chart()
        params = _best_params(run)
        self.params.setPlainText(json.dumps(params, ensure_ascii=False, indent=2) if params else 'Нет params в best.json')
        studio = _read_json(run.path / 'studio.json')
        self.note.setPlainText(str(studio.get('note', '')))

    def show_comparison(self, runs: list[RunInfo]) -> None:
        self._displayed_run = None
        self.chart_selector.setEnabled(False)
        self.heading.setText(f'Сравнение · {len(runs)}')
        self.summary.setText('Все значения прочитаны из артефактов выбранных прогонов.')
        rows = ('target', 'features', 'best_iou', 'best_f1', 'precision', 'recall', 'baseline', 'gap')
        self.table.setColumnCount(len(runs) + 1)
        self.table.setHorizontalHeaderLabels(['Поле', *(run.name for run in runs)])
        self.table.setRowCount(len(rows))
        for row_index, key in enumerate(rows):
            self.table.setItem(row_index, 0, _metric_item(key))
            row_values: list[float] = []
            for column, run in enumerate(runs, 1):
                values = {
                    'target': run.target,
                    'features': run.features,
                    'best_f1': run.best_f1,
                    'best_iou': run.best_iou,
                    'precision': _number(run.best, 'precision'),
                    'recall': _number(run.best, 'recall'),
                    'baseline': run.baseline_f1,
                    'gap': (
                        run.best_f1 - run.baseline_f1
                        if run.best_f1 is not None and run.baseline_f1 is not None
                        else None
                    ),
                }
                value = values[key]
                if isinstance(value, float):
                    row_values.append(value)
                text = f'{value:.4f}' if isinstance(value, float) else str(value or '—')
                self.table.setItem(row_index, column, _metric_item(text))
            if key in {'best_iou', 'best_f1', 'precision', 'recall', 'gap'} and row_values:
                best = max(row_values)
                for column in range(1, len(runs) + 1):
                    item = self.table.item(row_index, column)
                    try:
                        is_best = math.isclose(float(item.text()), best)
                    except (AttributeError, ValueError):
                        is_best = False
                    if is_best:
                        item.setBackground(QBrush(QColor('#E8F7EF')))
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
            elif key in {'target', 'features'}:
                texts = {
                    self.table.item(row_index, column).text()
                    for column in range(1, len(runs) + 1)
                }
                if len(texts) > 1:
                    for column in range(1, len(runs) + 1):
                        item = self.table.item(row_index, column)
                        font = item.font()
                        font.setBold(True)
                        item.setFont(font)
        self.chart.set_values([run.best_f1 for run in runs if run.best_f1 is not None])
        self._clear_run_details()
        self.params.setPlainText('\n\n'.join(
            f'{run.name}:\n{json.dumps(_best_params(run), ensure_ascii=False, indent=2)}'
            for run in runs
        ))
        self.note.clear()

    def update_chart(self, *_args) -> None:
        run = self._displayed_run
        if run is None:
            return
        rows = _metric_rows(_metrics_path(run))
        epochs: list[float] = []
        for index, row in enumerate(rows, 1):
            try:
                epochs.append(float(row.get('epoch', index)))
            except (TypeError, ValueError):
                epochs.append(float(index))

        def values(key: str) -> list[float]:
            result: list[float] = []
            for row in rows:
                try:
                    result.append(float(row.get(key, 'nan')))
                except (TypeError, ValueError):
                    result.append(float('nan'))
            return result

        selected = self.chart_selector.currentText()
        if selected == 'Функция потерь':
            series = {'Обучение': values('train_loss'), 'Валидация': values('val_loss')}
            message = 'В старом прогоне значения loss не записывались. Запустите обучение новой версии.'
            baseline = None
        elif selected == 'IoU':
            series = {'Обучение': values('train_iou'), 'Валидация': values('iou')}
            message = 'В metrics.csv нет значений IoU.'
            baseline = None
        else:
            series = {'Обучение': values('train_f1'), 'Валидация': values('f1')}
            message = 'В metrics.csv нет значений F1.'
            baseline = run.baseline_f1
        self.chart.set_series(
            series,
            x_values=epochs,
            baseline=baseline,
            empty_message=message,
        )

    def _populate_run_metrics(self, run: RunInfo) -> None:
        train = run.best.get('train') if isinstance(run.best.get('train'), dict) else {}
        val = run.best.get('val') if isinstance(run.best.get('val'), dict) else {}
        if not val:
            val = run.best
        for row, (name, metrics) in enumerate((('Обучение', train), ('Валидация', val))):
            self.metrics_table.setItem(row, 0, _metric_item(name))
            for column, key in enumerate(('iou', 'f1', 'precision', 'recall'), 1):
                value = metrics.get(key) if isinstance(metrics, dict) else None
                text = f'{float(value):.4f}' if isinstance(value, (int, float)) else '—'
                self.metrics_table.setItem(row, column, _metric_item(text))
        self._set_confusion(self.train_confusion, train.get('confusion') if isinstance(train, dict) else None)
        self._set_confusion(self.val_confusion, val.get('confusion') if isinstance(val, dict) else None)

    @staticmethod
    def _set_confusion(table: QTableWidget, matrix: Any) -> None:
        for row in range(2):
            for column in range(2):
                try:
                    value = int(matrix[row][column])
                    text = f'{value:,}'.replace(',', ' ')
                except (IndexError, TypeError, ValueError):
                    text = '—'
                table.setItem(row, column, _metric_item(text))

    def _clear_run_details(self) -> None:
        for row in range(2):
            for column in range(5):
                text = ('Обучение', 'Валидация')[row] if column == 0 else '—'
                self.metrics_table.setItem(row, column, _metric_item(text))
        self._set_confusion(self.train_confusion, None)
        self._set_confusion(self.val_confusion, None)

    def save_note(self) -> None:
        run = self.current_run()
        if run is None:
            return
        path = run.path / 'studio.json'
        value = _read_json(path)
        value['note'] = self.note.toPlainText()
        try:
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(path)
        except OSError as error:
            QMessageBox.warning(self, 'Не удалось сохранить', str(error))

    def continue_run(self) -> None:
        run = self.current_run()
        if run is None:
            return
        dialog = LaunchDialog(self.context, parent=self)
        dialog.restore_run(run)
        dialog.exec()

    def export_params(self) -> Path | None:
        run = self.current_run()
        root = self.context.project_root
        if run is None or root is None:
            return None
        params = _best_params(run)
        if not params:
            QMessageBox.warning(self, 'Нет параметров', 'В best.json нет params.')
            return None
        path = run.path.parent / f'{run.name}.params.json'
        try:
            with path.open('x', encoding='utf-8') as stream:
                json.dump(params, stream, ensure_ascii=False, indent=2)
        except FileExistsError:
            QMessageBox.information(self, 'Файл уже существует', str(path))
            return None
        except OSError as error:
            QMessageBox.warning(self, 'Не удалось записать', str(error))
            return None
        return path

    def final_run(self) -> None:
        run = self.current_run()
        root = self.context.project_root
        python = self.context.python_executable()
        if run is None or root is None or python is None:
            return
        final_data = root / 'exports_final'
        output = run.path.parent / f'final_{run.name}'
        params_path = run.path.parent / '.gui_configs' / f'final-{run.name}.params.json'
        if not final_data.is_dir():
            QMessageBox.warning(self, 'Нет финальных данных', f'Не найдено: {final_data}')
            return
        if output.exists():
            QMessageBox.warning(self, 'Финальный прогон уже есть', str(output))
            return
        params = _best_params(run)
        if not params:
            QMessageBox.warning(self, 'Нет параметров', 'В best.json нет params.')
            return
        epochs, accepted = QInputDialog.getInt(
            self, 'Финальный прогон', 'Число эпох', 30, 1, 10000
        )
        if not accepted:
            return
        try:
            write_json_exclusive(params_path, params)
        except (FileExistsError, OSError) as error:
            QMessageBox.warning(self, 'Не удалось записать params', str(error))
            return
        command = [
            str(root / 'hpo_pointnet.py'), '--data-dir', str(final_data), '--output-dir', str(output),
            '--target', run.target, '--features', run.features or 'xyz', '--fixed-params', str(params_path),
            '--n-trials', '1', '--epochs', str(epochs),
        ]
        process = self.context.processes.create(f'final:{run.name}', str(python), command, root)
        process.start()

    def open_folder(self) -> None:
        run = self.current_run()
        if run is not None:
            open_in_file_manager(run.path)

    def delete_run(self) -> None:
        run = self.current_run()
        if run is None:
            return
        if self._delete_path != run.path:
            self._delete_path = run.path
            self.delete_button.setText('Ещё раз — в корзину')
            QTimer.singleShot(5000, self._reset_delete)
            return
        path = run.path
        self._reset_delete()
        if QFile.moveToTrash(str(path)):
            self.context.index.invalidate()
        else:
            QMessageBox.warning(self, 'Не удалось удалить', f'Не удалось переместить в корзину: {path}')
        self.refresh()

    def _reset_delete(self) -> None:
        self._delete_path = None
        self.delete_button.setText('Удалить в корзину')


class AdvancedLivePage(StudioPage):
    """Мониторинг нескольких QProcess с метриками и полным логом."""

    def __init__(self, context, parent: QWidget | None = None) -> None:
        super().__init__(context, parent)
        self._connected: set[int] = set()
        self._stop_process: ManagedProcess | None = None
        self.add_header('Live', 'Реальные stdout/stderr, F1 и baseline каждого процесса.')
        body = QHBoxLayout()
        body.setSpacing(12)
        left, left_layout = panel()
        left.setMinimumWidth(275)
        left.setMaximumWidth(350)
        left_layout.addWidget(title_label('Процессы'))
        self.process_list = QListWidget()
        self.process_list.currentRowChanged.connect(self.select_process)
        left_layout.addWidget(self.process_list, 1)
        actions = QHBoxLayout()
        self.restart_button = QPushButton('Перезапустить')
        self.restart_button.setObjectName('secondaryButton')
        self.restart_button.clicked.connect(self.restart_process)
        self.stop_button = QPushButton('Остановить')
        self.stop_button.setObjectName('dangerButton')
        self.stop_button.clicked.connect(self.stop_process)
        actions.addWidget(self.restart_button)
        actions.addWidget(self.stop_button)
        left_layout.addLayout(actions)
        body.addWidget(left)

        center, center_layout = panel()
        header = QHBoxLayout()
        self.heading = title_label('Нет процессов')
        self.heading.setWordWrap(True)
        self.autoscroll = QCheckBox('Автопрокрутка')
        self.autoscroll.setChecked(True)
        header.addWidget(self.heading)
        header.addStretch(1)
        header.addWidget(self.autoscroll)
        center_layout.addLayout(header)
        self.summary = QLabel('Запустите обучение или тестирование.')
        self.summary.setObjectName('runSummary')
        self.summary.setWordWrap(True)
        center_layout.addWidget(self.summary)
        self.chart = SeriesChart()
        center_layout.addWidget(self.chart)
        self.trials = _metric_table(0, 5)
        self.trials.setObjectName('liveTrials')
        self.trials.setHorizontalHeaderLabels(['Trial', 'Эпоха', 'F1', 'Baseline', 'Отрыв'])
        self.trials.setMaximumHeight(190)
        self.trials.horizontalHeader().setMinimumSectionSize(51)
        center_layout.addWidget(self.trials)
        body.addWidget(center, 11)

        log_card, log_layout = panel()
        log_card.setMinimumWidth(325)
        log_header = QHBoxLayout()
        log_header.addWidget(title_label('Лента событий'))
        copy = QPushButton('Копировать')
        copy.setObjectName('secondaryButton')
        copy.clicked.connect(self.copy_log)
        log_header.addStretch(1)
        log_header.addWidget(copy)
        log_layout.addLayout(log_header)
        self.log = QPlainTextEdit()
        self.log.setObjectName('liveLog')
        self.log.setReadOnly(True)
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        log_layout.addWidget(self.log, 1)
        continue_button = QPushButton('Продолжить в форме')
        continue_button.setObjectName('secondaryButton')
        continue_button.clicked.connect(self.continue_in_form)
        log_layout.addWidget(continue_button)
        body.addWidget(log_card, 9)
        self.root.addLayout(body, 1)
        self.context.processes.changed.connect(self.refresh)
        self.context.processes.process_added.connect(self._connect_process)
        for process in self.context.processes.processes:
            self._connect_process(process)
        self.refresh()

    def _connect_process(self, process: ManagedProcess) -> None:
        identity = id(process)
        if identity in self._connected:
            return
        self._connected.add(identity)
        process.output_received.connect(lambda _text, target=process: self.process_updated(target))

    def selected_process(self) -> ManagedProcess | None:
        row = self.process_list.currentRow()
        values = self.context.processes.processes
        return values[row] if 0 <= row < len(values) else None

    def refresh(self) -> None:
        current = self.process_list.currentRow()
        self.process_list.blockSignals(True)
        self.process_list.clear()
        for process in self.context.processes.processes:
            snapshot = process.snapshot()
            f1 = f' · F1 {snapshot.last_f1:.4f}' if snapshot.last_f1 is not None else ''
            minutes, seconds = divmod(snapshot.seconds, 60)
            self.process_list.addItem(f'{snapshot.name}\n{snapshot.status} · {minutes:02d}:{seconds:02d}{f1}')
            self._connect_process(process)
        self.process_list.blockSignals(False)
        if self.context.processes.processes:
            self.process_list.setCurrentRow(min(max(current, 0), len(self.context.processes.processes) - 1))
            self.select_process(self.process_list.currentRow())
        else:
            self.heading.setText('Нет процессов')
            self.summary.setText('Нет Live-метрик: запустите обучение или тест.')
            self.log.clear()
            self.chart.set_values([])
            self.trials.setRowCount(0)

    def select_process(self, _row: int) -> None:
        process = self.selected_process()
        if process is None:
            return
        self.heading.setText(process.name)
        self._render_process(process)

    def process_updated(self, process: ManagedProcess) -> None:
        if process is self.selected_process():
            self._render_process(process)

    def _render_process(self, process: ManagedProcess) -> None:
        snapshot = process.snapshot()
        text = (
            process.full_log_text()
            if hasattr(process, 'full_log_text')
            else ''.join(process.log)
        )
        metrics = (
            [
                {
                    'trial': event.trial,
                    'epoch': event.epoch,
                    'f1': event.f1,
                    'baseline': event.baseline,
                }
                for event in process.epochs
            ]
            if getattr(process, 'epochs', None)
            else parse_live_metrics(text)
        )
        if snapshot.kind == 'prediction':
            self._render_prediction_process(process, snapshot, text)
            return
        last = metrics[-1] if metrics else None
        f1 = last['f1'] if last else snapshot.last_f1
        baseline = last['baseline'] if last else snapshot.last_baseline
        gap = f1 - baseline if f1 is not None and baseline is not None else None
        self.summary.setText(
            f'{snapshot.status} · {snapshot.seconds} с · F1: '
            f'{f1:.4f} · Baseline: {baseline:.4f} · Отрыв: {gap:+.4f}\n'
            f'{" ".join(snapshot.command)}'
            if f1 is not None and baseline is not None and gap is not None
            else f'{snapshot.status} · {snapshot.seconds} с\n{" ".join(snapshot.command)}'
        )
        self.chart.set_values(
            [float(item['f1']) for item in metrics],
            float(baseline) if baseline is not None else None,
        )
        self.trials.setRowCount(len(metrics))
        for row, item in enumerate(metrics):
            values = (
                item['trial'], item['epoch'], item['f1'], item['baseline'],
                item['f1'] - item['baseline'] if item['baseline'] is not None else None,
            )
            for column, value in enumerate(values):
                display = f'{value:.4f}' if isinstance(value, float) else ('—' if value is None else str(value))
                self.trials.setItem(row, column, _metric_item(display))
        self._set_colored_log(text)

    def _render_prediction_process(
        self,
        process: ManagedProcess,
        snapshot,
        text: str,
    ) -> None:
        completed = [
            event
            for event in getattr(process, 'predictions', [])
            if event.f1 is not None
        ]
        last = completed[-1] if completed else None
        scene_progress = ''
        if last is not None and last.scene_index is not None and last.scene_total is not None:
            scene_progress = f' · Сцена {last.scene_index}/{last.scene_total}'
        self.summary.setText(
            f'{snapshot.status} · {snapshot.seconds} с{scene_progress}'
            + (f' · F1: {last.f1:.4f}' if last is not None and last.f1 is not None else '')
            + f'\n{" ".join(snapshot.command)}'
        )
        self.chart.set_values([float(event.f1) for event in completed if event.f1 is not None])
        self.trials.setColumnCount(5)
        self.trials.setHorizontalHeaderLabels(
            ['Сцена', 'F1', 'Precision', 'Recall', 'Baseline']
        )
        self.trials.setRowCount(len(completed))
        for row, event in enumerate(completed):
            values = (
                event.scene_name or '—',
                event.f1,
                event.precision,
                event.recall,
                event.baseline,
            )
            for column, value in enumerate(values):
                display = (
                    f'{value:.4f}'
                    if isinstance(value, float)
                    else ('—' if value is None else str(value))
                )
                self.trials.setItem(row, column, _metric_item(display))
        self._set_colored_log(text)

    def _set_colored_log(self, text: str) -> None:
        scrollbar = self.log.verticalScrollBar()
        old_value = scrollbar.value()
        self.log.clear()
        cursor = self.log.textCursor()
        for line in text.splitlines(keepends=True):
            fmt = QTextCharFormat()
            lowered = line.casefold()
            if 'error' in lowered or 'traceback' in lowered or 'ошибк' in lowered:
                fmt.setForeground(QColor('#FF7B84'))
            elif 'f1=' in lowered:
                fmt.setForeground(QColor('#77E2A8'))
            elif line.startswith('==='):
                fmt.setForeground(QColor('#F4C66A'))
            else:
                fmt.setForeground(QColor('#D6E2F4'))
            cursor.insertText(line, fmt)
        if self.autoscroll.isChecked():
            cursor.movePosition(QTextCursor.MoveOperation.End)
            self.log.setTextCursor(cursor)
        else:
            scrollbar.setValue(old_value)

    def stop_process(self) -> None:
        process = self.selected_process()
        if process is None:
            return
        if self._stop_process is not process:
            self._stop_process = process
            self.stop_button.setText('Ещё раз — остановить')
            QTimer.singleShot(5000, self._reset_stop)
            return
        self._reset_stop()
        process.stop()

    def _reset_stop(self) -> None:
        self._stop_process = None
        self.stop_button.setText('Остановить')

    def restart_process(self) -> None:
        process = self.selected_process()
        if process is not None:
            process.restart()

    def copy_log(self) -> None:
        process = self.selected_process()
        if process is not None:
            text = (
                process.full_log_text()
                if hasattr(process, 'full_log_text')
                else ''.join(process.log)
            )
            QApplication.clipboard().setText(text)

    def continue_in_form(self) -> None:
        process = self.selected_process()
        if process is None:
            return
        dialog = LaunchDialog(self.context, parent=self)
        dialog.restore_command(list(process.command))
        dialog.exec()


class ResultSceneModel(QAbstractTableModel):
    """Таблица и список сцен используют один набор данных отчёта."""

    columns = ('scene', 'iou', 'f1', 'source', 'precision', 'recall', 'errors', 'not_covered')
    headers = ('Сцена', 'IoU', 'F1', 'Источник', 'Precision', 'Recall', 'FP + FN', 'Не покрыто')

    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []
        self.report_rows = []

    def replace(self, scenes):
        self.beginResetModel()
        self.report_rows = scenes
        self.rows = list(scenes)
        self.endResetModel()

    def set_prediction_metrics(self, row, metrics):
        original = self.report_rows[row]
        if metrics is None and self.rows[row] is original:
            return
        self.rows[row] = original if metrics is None else {**original, **metrics}
        self.dataChanged.emit(self.index(row, 1), self.index(row, len(self.columns) - 1))

    @staticmethod
    def metric_text(value):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            return '—'
        return f'{value:.4f}'

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]

    def data(self, index, role):
        if not index.isValid():
            return None
        scene = self.rows[index.row()]
        key = self.columns[index.column()]
        value = scene.get(key, '')
        if role == Qt.ItemDataRole.UserRole:
            return self.report_rows[index.row()]
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            if key == 'source':
                if scene is self.report_rows[index.row()]:
                    return 'JSON' if role == Qt.ItemDataRole.DisplayRole else 'Сохранённые метрики отчёта'
                return 'NPY' if role == Qt.ItemDataRole.DisplayRole else 'Пересчитано по полному прогнозу'
            if key in ('iou', 'f1', 'precision', 'recall'):
                return self.metric_text(value)
            if key == 'errors':
                matrix = scene.get('confusion')
                try:
                    value = int(matrix[0][1]) + int(matrix[1][0])
                except (IndexError, TypeError, ValueError):
                    value = ''
            return f'{value:.4f}' if isinstance(value, float) else str(value)
        if key == 'iou' and isinstance(value, (int, float)):
            if role == Qt.ItemDataRole.BackgroundRole:
                return QColor('#DDF7E8' if value >= 0.8 else '#FFF2CC' if value >= 0.6 else '#FFE1E5')
            if role == Qt.ItemDataRole.ForegroundRole:
                return QColor('#182236')


class AdvancedTestingPage(StudioPage):
    """Многосценовое тестирование и 3D-просмотр ошибок."""

    def __init__(self, context, parent: QWidget | None = None) -> None:
        super().__init__(context, parent)
        self.models: list[ArtifactInfo] = []
        self.datasets: list[DatasetInfo] = []
        self.result_paths: list[Path] = []
        self.current_result: dict[str, Any] = {}
        self.current_result_path: Path | None = None
        self._cloud: PointCloudData | None = None
        self._prediction: np.ndarray | None = None
        self._target = ''
        refresh = QPushButton('Перечитать')
        refresh.setObjectName('secondaryButton')
        refresh.clicked.connect(self._rescan)
        self.add_header(
            'Тестирование',
            'Модель × равномерно выбранные сцены → predict_scene.py → метрики и 3D.',
            [refresh],
        )
        body = QHBoxLayout()
        body.setSpacing(12)
        controls, controls_layout = panel()
        controls.setMinimumWidth(238)
        controls.setMaximumWidth(380)
        controls_layout.addWidget(title_label('Запуск теста'))
        controls_layout.addWidget(title_label('Модель', 'fieldLabel'))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(140)
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        controls_layout.addWidget(self.model_combo)
        load = QPushButton('Загрузить .pt в models/')
        load.setObjectName('secondaryButton')
        load.clicked.connect(self.import_model)
        controls_layout.addWidget(load)
        controls_layout.addWidget(title_label('Датасет', 'fieldLabel'))
        self.dataset_combo = QComboBox()
        self.dataset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.dataset_combo.currentIndexChanged.connect(self.update_scene_limit)
        controls_layout.addWidget(self.dataset_combo)
        controls_layout.addWidget(title_label('Число сцен', 'fieldLabel'))
        self.scene_count = QSpinBox()
        self.scene_count.setRange(1, 1)
        controls_layout.addWidget(self.scene_count)
        run = QPushButton('Тестировать')
        run.setObjectName('primaryButton')
        run.clicked.connect(self.run_test)
        controls_layout.addWidget(run)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(title_label('Результаты'))
        self.result_list = QListWidget()
        self.result_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.result_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.result_list.currentRowChanged.connect(self.select_result)
        controls_layout.addWidget(self.result_list, 1)
        body.addWidget(controls)

        details, details_layout = panel()
        details.setMinimumWidth(314)
        details_layout.addWidget(title_label('Метрики'))
        self.overall_metrics = QLabel('Итоговые метрики появятся после тестирования.')
        self.overall_metrics.setObjectName('infoNote')
        self.overall_metrics.setTextFormat(Qt.TextFormat.PlainText)
        self.overall_metrics.setWordWrap(True)
        details_layout.addWidget(self.overall_metrics)
        self.result_scene = QComboBox()
        self.result_scene.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.result_scene.currentIndexChanged.connect(self.select_result_scene)
        details_layout.addWidget(self.result_scene)
        self.metrics = QLabel('Результатов пока нет.')
        self.metrics.setObjectName('runSummary')
        self.metrics.setTextFormat(Qt.TextFormat.PlainText)
        self.metrics.setWordWrap(True)
        details_layout.addWidget(self.metrics)
        self.confusion = _metric_table(2, 2)
        details_layout.addWidget(self.confusion)
        self.scene_table = QTableView()
        self.scene_model = ResultSceneModel(self)
        self.scene_table.setModel(self.scene_model)
        self.result_scene.setModel(self.scene_model)
        self.scene_table.setShowGrid(False)
        self.scene_table.setWordWrap(False)
        self.scene_table.verticalHeader().hide()
        self.scene_table.verticalHeader().setDefaultSectionSize(32)
        self.scene_table.horizontalHeader().setResizeContentsPrecision(24)
        self.scene_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.scene_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.scene_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.scene_table.horizontalHeader().setMinimumSectionSize(64)
        self.scene_table.selectionModel().currentRowChanged.connect(
            lambda index, _: self.result_scene.setCurrentIndex(index.row()) if index.isValid() else None
        )
        details_layout.addWidget(self.scene_table, 1)
        body.addWidget(details, 1)

        preview, preview_layout = panel()
        preview.setMinimumWidth(363)
        preview.setProperty('compact', True)
        preview_layout.addWidget(title_label('3D-результат'))
        header = QHBoxLayout()
        header.addStretch(1)
        self.mode_buttons: dict[str, QPushButton] = {}
        for key, text in (('classes', 'Классы'), ('prediction', 'Предсказание'), ('errors', 'Ошибки')):
            button = QPushButton(text)
            button.setObjectName('segmentButton')
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, mode=key: self.set_visual_mode(mode))
            header.addWidget(button)
            self.mode_buttons[key] = button
        self.mode_buttons['classes'].setChecked(True)
        preview_layout.addLayout(header)
        self.canvas = PointCloudCanvas()
        self.canvas.setMinimumSize(310, 220)
        preview_layout.addWidget(self.canvas, 1)
        self.legend = QLabel('Выберите результат и сцену.')
        self.legend.setObjectName('legendText')
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.legend.setWordWrap(True)
        preview_layout.addWidget(self.legend)
        body.addWidget(preview, 1)
        self.root.addLayout(body, 1)
        self._snapshot = None
        self._refresh_requested = False
        self._scene_selection = None
        self._camera_scene = None
        self._wanted_model = None
        self._new_report = None
        self._report = LatestRead(self)
        self._report.ready.connect(self._display_report)
        self._report.failed.connect(self._read_error)
        self._preview = LatestRead(self)
        self._preview.ready.connect(self._display_cloud)
        self._preview.failed.connect(self._read_error)
        context.index.changed.connect(self._display_index)
        context.index.failed.connect(self._read_error)
        self.refresh()

    def _read_error(self, message):
        self.legend.setText(escape(message))

    def _rescan(self):
        # Прогноз хранится отдельно от JSON и может измениться сам по себе.
        self._refresh_requested = True
        self._reset_cloud()
        self.legend.setText('Проверка результатов…')
        self.context.index.refresh(force=True)

    def refresh(self):
        self.context.index.refresh()
        self._display_index()

    def choose_model(self, path):
        index = self.model_combo.findData(path)
        if index < 0:
            self._wanted_model = path
            self._rescan()
        else:
            self._wanted_model = None
            self.model_combo.setCurrentIndex(index)

    def _display_index(self):
        snapshot = self.context.index.snapshot
        reload_result = self._refresh_requested and not self.context.index.busy
        if reload_result:
            self._refresh_requested = False
        if self._snapshot is snapshot and not self._wanted_model and not reload_result:
            return
        previous = self._snapshot
        self._snapshot = snapshot
        root = snapshot.root
        if previous is not None and root != previous.root:
            self._wanted_model = None
            self._new_report = None
            self._scene_selection = None
            self._camera_scene = None
        previous_result = self._new_report or self.current_result_path
        previous_count = self.scene_count.value()
        previous_model = self.model_combo.currentData()
        previous_dataset = self.dataset_combo.currentData()
        self.model_combo.clear()
        self.dataset_combo.clear()
        self.models = list(snapshot.models)
        for item in self.models:
            self.model_combo.addItem(f'{item.run_name} · {item.relative_path or item.path.name}', str(item.path))
        for name, title in TARGET_TITLES.items():
            path = BASE_DIR / 'assets' / 'fusion' / name / 'best_model.pt'
            if path.is_file():
                self.model_combo.addItem(f'{title} · встроенная', str(path))
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(previous_model)))
        if self._wanted_model:
            index = self.model_combo.findData(self._wanted_model)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
                self._wanted_model = None
            elif not self.context.index.busy:
                self.model_combo.setCurrentIndex(-1)
                self._wanted_model = None
                self.legend.setText('Модель недоступна. Обновите список артефактов.')
        self.datasets = list(snapshot.datasets)
        for dataset in self.datasets:
            self.dataset_combo.addItem(f'{dataset.path.name} · {len(dataset.scenes)} сцен', str(dataset.path))
        self.dataset_combo.setCurrentIndex(max(0, self.dataset_combo.findData(previous_dataset)))
        self.update_scene_limit()
        self.scene_count.setValue(previous_count)
        if previous and previous.root == root and previous.reports == snapshot.reports and not self._new_report:
            if reload_result and self.current_result_path:
                # Принудительно перечитываем даже JSON с прежней датой изменения.
                self.select_result(self.result_list.currentRow())
            elif reload_result:
                self._reset_cloud()
            elif previous.datasets != snapshot.datasets:
                scene = self.result_scene.currentData()
                if isinstance(scene, dict) and self._source_changed(previous, snapshot):
                    self._load_result_cloud(scene)
            return
        self._reset_result()
        self.result_list.clear()
        self.result_paths = [path for path, _ in snapshot.reports]
        for path in self.result_paths:
            folder = path.parent.parent if path.parent.name == 'pred' else path.parent
            local = root is not None and path.is_relative_to(root)
            label = folder.name if local else str(folder)
            item = QListWidgetItem(f'{label} · {path.stem.removeprefix("scenes__")}')
            item.setToolTip(str(path.relative_to(root) if local else path))
            self.result_list.addItem(item)
        if self.result_paths:
            row = self.result_paths.index(previous_result) if previous_result in self.result_paths else 0
            self._new_report = None
            self.result_list.setCurrentRow(row)

    def update_scene_limit(self) -> None:
        index = self.dataset_combo.currentIndex()
        count = len(self.datasets[index].scenes) if 0 <= index < len(self.datasets) else 1
        self.scene_count.setMaximum(max(1, count))
        self.scene_count.setValue(min(self.scene_count.value(), max(1, count)))

    def import_model(self) -> None:
        root = self.context.project_root
        if root is None:
            return
        selected, _filter = QFileDialog.getOpenFileName(self, 'Загрузить модель', '', 'PyTorch (*.pt)')
        if not selected:
            return
        source = Path(selected)
        models = root / 'models'
        models.mkdir(parents=True, exist_ok=True)
        target = models / source.name
        if target.exists():
            QMessageBox.warning(self, 'Модель уже есть', str(target))
            return
        try:
            shutil.copy2(source, target)
        except OSError as error:
            QMessageBox.warning(self, 'Не удалось скопировать', str(error))
            return
        self.choose_model(str(target))

    def run_test(self) -> None:
        root = self.context.project_root
        python = self.context.python_executable()
        model_data = self.model_combo.currentData()
        index = self.dataset_combo.currentIndex()
        if root is None or python is None or not model_data or not 0 <= index < len(self.datasets):
            QMessageBox.warning(self, 'Не готово к тесту', 'Выберите модель, датасет и проверьте окружение.')
            return
        dataset = self.datasets[index]
        count = min(self.scene_count.value(), len(dataset.scenes))
        indices = np.linspace(0, len(dataset.scenes) - 1, count, dtype=int)
        scenes = [dataset.scenes[int(i)].path for i in sorted(set(indices.tolist()))]
        checkpoint = Path(model_data)
        tag = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        model_name = checkpoint.parent.name if checkpoint.stem == 'best_model' else checkpoint.stem
        output = root / 'tests' / f'run-{model_name}__{dataset.path.name}'
        manifest = output / f'input__{tag}.json'
        try:
            output.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps(list(map(str, scenes))), encoding='utf-8')
        except OSError as error:
            QMessageBox.warning(self, 'Не удалось сохранить список сцен', str(error))
            return
        arguments = [
            str(ML_DIR / 'predict_scene.py'), '--checkpoint', str(checkpoint),
            '--scene-list', str(manifest), '--out-dir', str(output), '--tag', tag,
        ]
        process = self.context.processes.create(f'test:{checkpoint.stem}', str(python), arguments, root)
        process.finished.connect(lambda code: self._select_new_report(output, tag, code))
        process.start()

    def _select_new_report(self, output, tag, code):
        if not code and self.context.project_root and output.is_relative_to(self.context.project_root):
            self._new_report = output / f'scenes__{tag}.json'

    def _reset_cloud(self) -> None:
        self._preview.cancel()
        self._cloud = None
        self._prediction = None
        self._preview_error = ''
        self.canvas.clear_cloud()
        self.legend.setText('Выберите результат и сцену.')
        for button in self.mode_buttons.values():
            button.setEnabled(False)

    def _source_changed(self, previous, snapshot):
        # У перенесённой сцены проверяем и возможные одноимённые файлы.
        if self._cloud is None:
            return True
        name = self._cloud.path.name

        def candidates(index):
            return [item for dataset in index.datasets for item in dataset.scenes
                    if item.path.name == name]

        return candidates(previous) != candidates(snapshot)

    def _reset_result(self) -> None:
        self._report.cancel()
        self._reset_cloud()
        self.current_result = {}
        self.current_result_path = None
        self.scene_model.replace([])
        self.confusion.clearContents()
        self.metrics.setText('Результатов пока нет.')
        self.overall_metrics.setText('Итоговые метрики появятся после тестирования.')
        self.overall_metrics.setToolTip('')

    def select_result(self, row: int) -> None:
        self._reset_result()
        if not 0 <= row < len(self.result_paths):
            return
        path = self.result_paths[row]
        self.current_result_path = path
        self.overall_metrics.setText('Чтение отчёта…')
        self._report.start(_read_json, path)

    def _display_report(self, result_data):
        self.current_result = result_data
        model = result_data.get('model')
        model = model if isinstance(model, dict) else {}
        self._target = str(model.get('target') or '')
        checkpoint = str(model.get('checkpoint') or '')
        self.overall_metrics.setToolTip(checkpoint)
        name = TARGET_TITLES.get(self._target, self._target)
        if checkpoint:
            path = PureWindowsPath(checkpoint)
            # В большинстве проектов все веса называются best.pt или best_model.pt.
            parts = path.parts[-3:] if path.parent.name.startswith('trial_') else path.parts[-2:]
            model_path = self.overall_metrics.fontMetrics().elidedText(
                '/'.join(parts), Qt.TextElideMode.ElideMiddle, 220
            )
            name = ' · '.join(filter(None, (name, model_path)))
        self._result_model = name or 'не указана'
        scenes = (
            result_data.get('scenes')
            if isinstance(result_data.get('scenes'), list)
            else []
        )
        scenes = [scene for scene in scenes if isinstance(scene, dict)]
        row = next(
            (i for i, scene in enumerate(scenes)
             if (self.current_result_path, scene.get('path') or scene.get('scene')) == self._scene_selection),
            0 if scenes else -1,
        )
        self.result_scene.blockSignals(True)
        self.scene_model.replace(scenes)
        self.result_scene.setCurrentIndex(row)
        self.result_scene.blockSignals(False)
        if scenes:
            self._show_summary()
            self.select_result_scene(row)
        else:
            self.overall_metrics.setText('Итоговых метрик пока нет.')
            self.metrics.setText('Файл результата пока не содержит готовых сцен.')

    def _show_summary(self):
        scenes = self.scene_model.report_rows
        valid = (row for row in scenes
                 if type(row.get('f1')) in (int, float) and 0 <= row['f1'] <= 1)
        best = max(valid, key=lambda row: row['f1'], default={})
        aggregate = self._aggregate_metrics(scenes)
        metric = ResultSceneModel.metric_text
        self.overall_metrics.setText(
            f'Модель отчёта (JSON): {self._result_model}\n'
            f'Готово: {self.current_result.get("done", len(scenes))}/'
            f'{self.current_result.get("total", len(scenes))} · '
            f'Все сцены: IoU {metric(aggregate.get("iou"))} · F1 {metric(aggregate.get("f1"))} · '
            f'Precision {metric(aggregate.get("precision"))} · Recall {metric(aggregate.get("recall"))} · '
            f'Лучшая сцена: {best.get("scene", "—")}'
        )

    @staticmethod
    def _aggregate_metrics(scenes: list[Any]) -> dict[str, float]:
        tn = fp = fn = tp = 0
        for scene in scenes:
            matrix = scene.get('confusion') if isinstance(scene, dict) else None
            try:
                counts = [int(matrix[i][j]) for i in range(2) for j in range(2)]
            except (IndexError, KeyError, TypeError, ValueError, OverflowError):
                continue
            tn += counts[0]
            fp += counts[1]
            fn += counts[2]
            tp += counts[3]
        if not (tn or fp or fn or tp):
            return {}
        return {
            'iou': tp / max(1, tp + fp + fn),
            'f1': 2 * tp / max(1, 2 * tp + fp + fn),
            'precision': tp / max(1, tp + fp),
            'recall': tp / max(1, tp + fn),
        }

    def select_result_scene(self, index: int) -> None:
        scene = self.result_scene.itemData(index)
        if not isinstance(scene, dict):
            return
        self._scene_selection = (self.current_result_path, scene.get('path') or scene.get('scene'))
        if self.scene_table.currentIndex().row() != index:
            self.scene_table.selectRow(index)
        self._load_result_cloud(scene)

    def _show_scene_metrics(self, scene, source='Из отчёта'):
        self.confusion.clearContents()
        confusion = scene.get('confusion')
        if isinstance(confusion, list) and len(confusion) == 2:
            for row in range(2):
                for column in range(2):
                    try:
                        value = int(confusion[row][column])
                    except (IndexError, KeyError, TypeError, ValueError, OverflowError):
                        value = 0
                    item = _metric_item(f'{value:,}'.replace(',', ' '))
                    color = (
                        ERROR_COLORS[1]
                        if (row, column) == (0, 0)
                        else ERROR_COLORS[6]
                        if (row, column) == (0, 1)
                        else ERROR_COLORS[9]
                        if (row, column) == (1, 0)
                        else ERROR_COLORS[3]
                    )
                    item.setBackground(QBrush(QColor(color)))
                    item.setForeground(QBrush(QColor('#FFFFFF')))
                    self.confusion.setItem(row, column, item)
        metric = ResultSceneModel.metric_text
        self.metrics.setText(
            f'{source}: {scene.get("scene", "—")} · IoU {metric(scene.get("iou"))} · '
            f'F1 {metric(scene.get("f1"))} · '
            f'Precision {metric(scene.get("precision"))} · '
            f'Recall {metric(scene.get("recall"))} · '
            f'Baseline {metric(scene.get("baseline_f1"))}'
        )

    @staticmethod
    def _resolve_scene(scene, root, datasets) -> Path:
        original = str(scene.get('path') or '')
        path = Path(original)
        if not path.is_absolute() and root:
            path = root / path
        if original and path.is_file():
            return path
        name = PureWindowsPath(str(scene.get('scene') or original)).name
        candidates = [s.path for d in datasets for s in d.scenes if s.path.name == name]
        if len(candidates) > 1:
            raise ValueError(f'Несколько сцен {name}. Оставьте нужную папку или повторите тест.')
        if not candidates:
            raise ValueError(f'Не найдена сцена {name}. Подключите её папку в «Датасетах».')
        return candidates[0]

    def _load_result_cloud(self, scene: dict[str, Any]) -> None:
        self._reset_cloud()
        if self.current_result_path is None:
            return
        self.scene_model.set_prediction_metrics(self.result_scene.currentIndex(), None)
        self._show_scene_metrics(scene)
        self.legend.setText('Загрузка сцены и проверка прогноза…')
        self._preview.start(self._read_cloud, scene, self.current_result_path,
                            self.context.project_root, self.datasets, self._target)

    @staticmethod
    def _read_cloud(scene, report, root, datasets, target):
        from predict_scene import scene_metrics

        scene_path = AdvancedTestingPage._resolve_scene(scene, root, datasets)
        if scene.get('sha256'):
            with scene_path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != scene['sha256']:
                    raise ValueError('Содержимое сцены изменилось. Повторите тест.')
        cloud = load_point_cloud(scene_path, max_points=250_000)
        if scene.get('points') is not None and int(scene['points']) != cloud.source_count:
            raise ValueError('Число точек отличается от отчёта. Повторите тест.')
        tag = report.stem.removeprefix('scenes__')
        prediction = report.parent / f'{scene_path.stem}__{tag}.npy'
        try:
            if not prediction.is_file():
                raise ValueError(f'Нет прогноза {prediction.name}. Повторите тест.')
            raw = np.load(prediction, mmap_mode='r', allow_pickle=False)
            if raw.ndim != 1 or len(raw) != cloud.source_count or cloud.invalid_count:
                raise ValueError('Точки прогноза и сцены не совпадают. Повторите тест.')
            if not np.isin(raw, [0, 1, 255]).all():
                raise ValueError('Ожидается бинарный прогноз с кодами 0, 1 и 255.')
            # Метрики считаем по полной сцене тем же кодом, что и при тесте.
            # Для OpenGL ниже остаётся только равномерная выборка.
            metrics = None
            if target in TARGET_CLASS_IDS:
                source = np.load(scene_path, mmap_mode='r', allow_pickle=False)
                if source.shape[1] >= 4:
                    metrics = scene_metrics(raw, source, target)
            indices = np.linspace(0, len(raw) - 1, cloud.rendered_count, dtype=np.int64)
            return cloud, np.asarray(raw[indices], dtype=np.uint8), '', metrics
        except (OSError, EOFError, TypeError, ValueError, AttributeError) as error:
            return cloud, None, escape(str(error)), None

    def _display_cloud(self, result):
        self._cloud, self._prediction, self._preview_error, metrics = result
        if metrics is not None:
            # Сводка остаётся снимком из JSON. В таблице отмечаем источник
            # каждой строки, чтобы отличить пересчитанные сцены от остальных.
            row = self.result_scene.currentIndex()
            scene = self.scene_model.report_rows[row]
            self.scene_model.set_prediction_metrics(row, metrics)
            metric = ResultSceneModel.metric_text
            changed = any(
                scene.get(key) is not None and metric(scene[key]) != metric(metrics[key])
                for key in ('iou', 'f1', 'precision', 'recall', 'baseline_f1')
            ) or any(
                scene.get(key) is not None and scene[key] != metrics[key]
                for key in ('confusion', 'not_covered')
            )
            source = 'Пересчёт по NPY'
            if changed:
                source = 'Прогноз расходится с отчётом.\n' + source
            self._show_scene_metrics({**scene, **metrics}, source)
        self.mode_buttons['classes'].setEnabled(True)
        if self._prediction is not None:
            self.mode_buttons['prediction'].setEnabled(True)
            self.mode_buttons['errors'].setEnabled(self._target in TARGET_CLASS_IDS)
        mode = next((key for key, button in self.mode_buttons.items()
                     if button.isChecked() and button.isEnabled()), 'classes')
        self.set_visual_mode(mode)

    def set_visual_mode(self, mode: str) -> None:
        for key, button in self.mode_buttons.items():
            button.setChecked(key == mode)
        if self._cloud is None:
            return
        classes = self._cloud.classes
        legend = _legend_html((('Исходные классы', '#356DF3'),))
        palette = TEST_CLASS_COLORS
        if mode == 'prediction' and self._prediction is not None:
            classes = np.where(self._prediction == 255, 7, np.where(self._prediction == 1, 3, 1)).astype(np.int32)
            palette = ERROR_COLORS
            legend = _legend_html(
                (
                    ('Фон', ERROR_COLORS[1]),
                    ('Цель', ERROR_COLORS[3]),
                    ('Не покрыто', ERROR_COLORS[7]),
                )
            )
        elif mode == 'errors' and self._prediction is not None:
            targets = TARGET_CLASS_IDS.get(self._target, ())
            truth = np.isin(self._cloud.classes, targets)
            pred = self._prediction
            classes = np.full(len(pred), 1, dtype=np.int32)  # TN
            classes[(pred == 1) & truth] = 3  # TP, зелёный
            classes[(pred == 1) & ~truth] = 6  # FP, красный
            classes[(pred == 0) & truth] = 9  # FN, светло-голубой
            classes[pred == 255] = 7  # не покрыто
            palette = ERROR_COLORS
            legend = _legend_html(
                (
                    ('TP · верно найдена цель', ERROR_COLORS[3]),
                    ('FP · ложная цель', ERROR_COLORS[6]),
                    ('FN · пропущенная цель', ERROR_COLORS[9]),
                    ('TN · верный фон', ERROR_COLORS[1]),
                    ('Не покрыто', ERROR_COLORS[7]),
                )
            )
        displayed = PointCloudData(
            path=self._cloud.path,
            points=self._cloud.points,
            classes=np.asarray(classes, dtype=np.int32),
            center=self._cloud.center,
            bounds_min=self._cloud.bounds_min,
            bounds_max=self._cloud.bounds_max,
            source_count=self._cloud.source_count,
            invalid_count=self._cloud.invalid_count,
            rgb=self._cloud.rgb,
        )
        self.canvas.set_cloud(displayed, preserve_camera=self._camera_scene == displayed.path)
        self._camera_scene = displayed.path
        self.canvas.set_point_size(2.4)
        for class_id in displayed.unique_classes:
            normalized = int(class_id)
            self.canvas.set_class_size(normalized, 0.9)
            color = palette.get(normalized)
            if color is not None:
                self.canvas.set_class_color(normalized, QColor(color))
        self.legend.setText(legend + (f"<br>{self._preview_error}" if self._preview_error else ""))


ADVANCED_STUDIO_PAGES = {
    'runs': AdvancedRunsPage,
    'live': AdvancedLivePage,
    'testing': AdvancedTestingPage,
    'artifacts': AdvancedArtifactsPage,
}

