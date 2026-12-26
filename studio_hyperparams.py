"""Поля ручного запуска для пространства поиска PointNet++ версии 7."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# Порядок задаёт три строки формы. Пределы совпадают с run_trial в hpo_pointnet.py.
NUMERIC_FIELDS = {
    'lr': ('Скорость обучения', 0.001, 1e-4, 1e-2),
    'weight_decay': ('Затухание весов', 0.0001, 1e-5, 1e-1),
    'dropout': ('Доля отключаемых нейронов', 0.2, 0.0, 0.5),
    'n_points_l0': ('Точек FPS в первом слое', 2048, 1024, 4096),
    'radius_l0': ('Радиус первого слоя', 0.1, 0.05, 0.5),
    'nsample': ('Соседей в радиусе', 32, 16, 64),
}
CHOICES = {
    'batch_size': ('Патчей в батче', 2, (2, 3, 4)),
    'n_sa_layers': ('Число SA-слоёв', 3, (2, 3, 4)),
    'use_MSG': ('Несколько масштабов (MSG)', False, (False, True)),
}
FIXED_PARAM_DEFAULTS = {key: info[1] for key, info in (NUMERIC_FIELDS | CHOICES).items()}


def _decimal(value: float) -> str:
    # Не терять точность при импорте best.json и не превращать 0,00001 в 1e-05.
    return format(Decimal(str(value)), 'f').replace('.', ',')


def validate_fixed_params(value: object, *, for_editing: bool = False) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError('конфигурация должна быть JSON-объектом')
    missing = set(FIXED_PARAM_DEFAULTS) - set(value)
    extra = set(value) - set(FIXED_PARAM_DEFAULTS)
    if missing or extra:
        parts = []
        if missing:
            parts.append('нет: ' + ', '.join(sorted(missing)))
        if extra:
            parts.append('лишние: ' + ', '.join(sorted(map(str, extra))))
        raise ValueError('неверный набор параметров (' + ', '.join(parts) + ')')

    for key, (title, default, minimum, maximum) in NUMERIC_FIELDS.items():
        raw = value[key]
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise TypeError(f'{title} ({key}): ожидается число')
        if isinstance(default, int) and not isinstance(raw, int):
            raise TypeError(f'{title} ({key}): ожидается целое число')
        # Старые прогоны могли использовать другой диапазон вещественных
        # значений. Показываем их без округления, но не допускаем к запуску.
        if for_editing and isinstance(default, float) and math.isfinite(raw):
            continue
        if not minimum <= raw <= maximum:
            raise ValueError(f'{title} ({key}): допустимо от {_decimal(minimum)} до {_decimal(maximum)}')
    for key, (title, default, choices) in CHOICES.items():
        if type(value[key]) is not type(default) or value[key] not in choices:
            raise ValueError(f'{title} ({key}): недопустимое значение')
    return dict(value)


def best_configuration(runs: Path, target: str, features: str):
    """Брать один реальный набор с лучшим F1 для того же класса и признаков."""
    best = fallback = None
    for path in sorted(runs.glob('*/best.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict) or data.get('target') != target or data.get('features') != features:
                continue
            if data.get('search_space', 7) != 7:
                continue
            score = data.get('f1')
            if type(score) not in (int, float) or not 0 <= score <= 1:
                continue
            params = validate_fixed_params(data.get('params'), for_editing=True)
            try:
                validate_fixed_params(params)
            except ValueError:
                if fallback is None or score > fallback[0]:
                    fallback = (score, path.parent.name, params)
            else:
                if best is None or score > best[0]:
                    best = (score, path.parent.name, params)
        except (ValueError, TypeError, OSError):
            continue
    return best or fallback


class _Choice(QWidget):
    """Группа переключателей, работающая и с целыми значениями, и с bool."""

    def __init__(self, values: tuple):
        super().__init__()
        self.values = values
        self.group = QButtonGroup(self)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        for index, value in enumerate(values):
            button = QPushButton(('Нет', 'Да')[value] if isinstance(value, bool) else str(value))
            button.setObjectName('segmentButton')
            button.setCheckable(True)
            button.setAutoDefault(False)
            self.group.addButton(button, index)
            layout.addWidget(button, 1)

    def setValue(self, value) -> None:
        self.group.button(self.values.index(value)).setChecked(True)

    def value(self):
        return self.values[self.group.checkedId()]


def _label(text: str, name: str = 'launchFormLabel') -> QLabel:
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


class HyperparameterEditor(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName('studioCard')
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 14)
        root.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(_label('Гиперпараметры модели', 'panelTitle'), 1)
        self.autofill = QPushButton('Заполнить по лучшему F1')
        self.autofill.setAutoDefault(False)
        self.autofill.setObjectName('secondaryButton')
        self.autofill.setToolTip('Использовать лучший прогон с тем же целевым классом и признаками')
        header.addWidget(self.autofill)
        root.addLayout(header)
        self.source = _label('', 'mutedText')
        self.source.hide()
        root.addWidget(self.source)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(5)
        self.fields: dict[str, QLineEdit | QSpinBox | _Choice] = {}
        for column in range(3):
            grid.setColumnStretch(column, 1)
        for index, (key, (title, default, minimum, maximum)) in enumerate(NUMERIC_FIELDS.items()):
            row, col = divmod(index, 3)
            row *= 5
            field = QSpinBox() if isinstance(default, int) else QLineEdit()
            if isinstance(field, QSpinBox):
                field.setRange(minimum, maximum)
            else:
                field.textEdited.connect(self._update_warning)
            field.setAccessibleName(title)
            hint = f'{_decimal(minimum)} – {_decimal(maximum)}'
            if key == 'radius_l0':
                hint += ' радиуса патча'
            field.setToolTip(f'{key} · {hint}')
            grid.addWidget(_label(title), row, col)
            grid.addWidget(field, row + 1, col)
            grid.addWidget(_label(hint, 'mutedText'), row + 2, col)
            self.fields[key] = field
        for col, (key, (title, _, choices)) in enumerate(CHOICES.items()):
            field = _Choice(choices)
            field.setAccessibleName(title)
            field.setToolTip(key)
            grid.addWidget(_label(title), 3, col)
            grid.addWidget(field, 4, col)
            self.fields[key] = field
        root.addLayout(grid)
        mode = QHBoxLayout()
        self.strategy = QComboBox()
        self.strategy.setAccessibleName('Режим обучения')
        self.strategy.addItem('Обучить один раз', 'once')
        self.strategy.addItem('Начать подбор Optuna с этих значений', 'search')
        mode.addWidget(self.strategy, 1)
        count = _label('Испытаний')
        self.trials = QSpinBox()
        self.trials.setAccessibleName('Количество испытаний, включая первое')
        self.trials.setRange(1, 10_000)
        mode.addWidget(count)
        mode.addWidget(self.trials)
        count.hide()
        self.trials.hide()
        self.strategy.currentIndexChanged.connect(lambda index: count.setVisible(index == 1))
        self.strategy.currentIndexChanged.connect(lambda index: self.trials.setVisible(index == 1))
        root.addLayout(mode)
        self.set_parameters(FIXED_PARAM_DEFAULTS)

    def set_source(self, text: str) -> None:
        self._source = text
        self._update_warning()

    def _update_warning(self) -> None:
        text = self._source
        try:
            self.parameters()
        except (ValueError, TypeError) as error:
            text = f'{text}\nПеред запуском исправьте поле. {error}'.strip()
        self.source.setText(text)
        self.source.setVisible(bool(text))

    def set_parameters(self, params: dict, source: str = '') -> None:
        for key, value in validate_fixed_params(params, for_editing=True).items():
            field = self.fields[key]
            if isinstance(field, QLineEdit):
                field.setText(_decimal(value))
                field.setCursorPosition(0)
            else:
                field.setValue(value)
        self.set_source(source)

    def parameters(self) -> dict:
        result = {}
        for key, field in self.fields.items():
            if isinstance(field, QLineEdit):
                try:
                    result[key] = float(field.text().strip().replace(',', '.'))
                except ValueError:
                    raise ValueError(f'{NUMERIC_FIELDS[key][0]}: введите число') from None
            else:
                result[key] = field.value()
        return validate_fixed_params(result)
