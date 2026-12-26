"""Диалоги реального запуска обучения и тестирования моделей."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from PySide6.QtCore import QProcessEnvironment, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from resources import BASE_DIR
from studio_context import StudioContext
from studio_data import RunInfo
from studio_hyperparams import (
    FIXED_PARAM_DEFAULTS,
    HyperparameterEditor,
    best_configuration,
    validate_fixed_params,
)

__all__ = [
    'FIXED_PARAM_DEFAULTS', 'LaunchDialog', 'PathField', 'TestModelDialog',
    'format_command', 'launch_compatibility_differences', 'parse_extra_arguments',
    'validate_fixed_params', 'write_json_exclusive',
]

TARGETS = ('ground', 'vegetation', 'noise', 'building', 'water')
RUN_ALL_TASKS = ('2', '3', '4', '5', '6', '7', 'final')
EXISTING_STUDY = (
    'Папка прогона уже существует. Optuna применяет свою конфигурацию только '
    'в начале нового исследования. Выберите новое имя или отключите «Свою конфигурацию».'
)
STRUCTURED_FLAGS = {
    '--data-dir',
    '--output-dir',
    '--target',
    '--features',
    '--seed',
    '--n-trials',
    '--epochs',
    '--patch-points',
    '--patches-per-scene',
    '--workers',
    '--fixed-params',
    '--loss',
    '--focal-gamma',
    '--lovasz-weight',
    '--class-weight-power',
    '--equibatch',
    '--equibatch-positive-fraction',
    '--amp',
    '--data',
    '--final-data',
    '--runs',
    '--tasks',
    '--final-epochs',
}


def format_command(command: list[str]) -> str:
    if os.name == 'nt':
        return subprocess.list2cmdline(command)
    import shlex

    return shlex.join(command)


def parse_extra_arguments(value: str) -> list[str]:
    """Разобрать дополнительные CLI-аргументы без запуска shell."""
    if not value.strip():
        return []
    if os.name == 'nt':
        # POSIX-режим считает ``\`` экранированием и ломает
        # обычные Windows-пути вроде C:\\data\\exports. Режим
        # posix=False сохраняет пути, но оставляет обрамляющие
        # кавычки, поэтому снимаем только целую внешнюю пару.
        raw_arguments = shlex.split(value, posix=False)
        arguments = [
            argument[1:-1]
            if len(argument) >= 2
            and argument[0] == argument[-1]
            and argument[0] in {'"', "'"}
            else argument
            for argument in raw_arguments
        ]
    else:
        arguments = shlex.split(value, posix=True)
    if any('\x00' in argument for argument in arguments):
        raise ValueError('аргументы не могут содержать NUL')
    return arguments


def write_json_exclusive(path: Path, value: object) -> None:
    """Записать JSON атомарно и не перезаписывать чужую конфигурацию."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') == payload:
            return
        raise FileExistsError(f'файл уже существует и отличается: {path}')
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{time.time_ns()}.tmp')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            stream.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def launch_compatibility_differences(
    output: Path, expected: dict[str, object], project: Path | None = None,
) -> list[str]:
    """Без Optuna проверить параметры продолжаемого study по split.json."""
    if not output.exists():
        return []
    if not (output / 'study.db').is_file():
        return ['каталог существует, но study.db отсутствует']
    split = output / 'split.json'
    if not split.is_file():
        return ['нельзя проверить совместимость: нет split.json']
    try:
        stored = json.loads(split.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        return [f'не читается split.json: {error}']
    if not isinstance(stored, dict):
        return ['неверный формат split.json']
    differences = []
    for key, requested in expected.items():
        actual = stored.get(key)
        if key == 'data_dir' and isinstance(actual, str):
            try:
                root = project or Path.cwd()
                previous = root / Path(actual).expanduser()
                current = root / Path(str(requested)).expanduser()
                equal = previous.resolve() == current.resolve()
            except OSError:
                equal = actual == requested
        else:
            equal = actual == requested
        if not equal:
            differences.append(f'{key}: было {actual!r}, запрошено {requested!r}')
    return differences


class PathField(QWidget):
    changed = Signal(str)

    def __init__(
        self,
        value: str = '',
        *,
        directory: bool = True,
        file_filter: str = 'Все файлы (*)',
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.directory = directory
        self.file_filter = file_filter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.edit = QLineEdit(value)
        self.button = QPushButton('Обзор…')
        self.button.setObjectName('secondaryButton')
        self.button.clicked.connect(self._browse)
        self.edit.textChanged.connect(self.changed)
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.button)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, value: str) -> None:
        self.edit.setText(value)

    def _browse(self) -> None:
        start = self.text()
        if self.directory:
            selected = QFileDialog.getExistingDirectory(self, 'Выберите папку', start)
        else:
            selected, _filter = QFileDialog.getOpenFileName(
                self,
                'Выберите файл',
                start,
                self.file_filter,
            )
        if selected:
            self.setText(selected)


class LaunchDialog(QDialog):
    process_started = Signal(object)

    def __init__(
        self,
        context: StudioContext,
        dataset: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.context = context
        self.setObjectName('launchDialog')
        self.setWindowTitle('Новый запуск ML Studio')
        available = self.screen().availableGeometry()
        self.resize(820, min(820, available.height() - 52))
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 22)
        root.setSpacing(14)
        title = QLabel('Новый запуск')
        title.setObjectName('dialogTitle')
        subtitle = QLabel(
            'Одиночный подбор запускает hpo_pointnet.py, сценарий задач — '
            'run_all.py. Команда внизу совпадает с запускаемой.'
        )
        subtitle.setObjectName('dialogSubtitle')
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        form_host = QWidget()
        form_host.setObjectName('launchFormHost')
        self.form = QFormLayout(form_host)
        self.form.setSpacing(10)
        project = context.project_root
        default_dataset = dataset or (project / 'exports' if project else Path())
        default_final = project / 'exports_final' if project else Path()
        default_runs = project / 'runs' if project else Path()

        self.mode = QComboBox()
        self.mode.addItem('Подбор для одного класса', 'single')
        self.mode.addItem('Сценарий задач run_all.py', 'scenario')
        self.dataset = PathField(str(default_dataset))
        self.final_dataset = PathField(str(default_final))
        self.runs_dir = PathField(str(default_runs))
        self.tasks = QLineEdit('2 3 4 5 6 7')
        self.tasks.setPlaceholderText('2 3 4 5 6 7 final')
        self.target = QComboBox()
        self.target.addItems(TARGETS)
        self.features = QComboBox()
        self.features.addItems(('xyz', 'xyz_hag'))
        self.run_name = QLineEdit('ground_xyz')
        self.seed = self._spin(0, 1_000_000, 42)
        self.trials = self._spin(1, 10_000, 25)
        self.epochs = self._spin(1, 10_000, 10)
        self.patch_points = self._spin(128, 10_000_000, 16_384)
        self.patches_per_scene = self._spin(1, 10_000, 2)
        self.workers = self._spin(0, 128, 0)
        self.loss = QComboBox()
        self.loss.addItems(('ce', 'focal', 'focal_lovasz'))
        self.focal_gamma = self._double_spin(0.01, 100.0, 2.0, 2)
        self.lovasz_weight = self._double_spin(0.0, 1.0, 0.5, 2)
        self.class_weight_power = self._double_spin(0.0, 1.0, 1.0, 2)
        self.equibatch = QCheckBox('Балансировать патчи цели и фона')
        self.equibatch.setChecked(True)
        self.target_fraction = self._double_spin(0.05, 0.95, 0.50, 2)
        self.target_fraction.setSingleStep(0.05)
        self.final_epochs = self._spin(1, 10_000, 30)
        self.device = QComboBox()
        self.device.addItem('Авто', 'auto')
        self.device.addItem('Только CPU', 'cpu')
        self.device.addItem('CUDA (GPU 0)', 'cuda')
        self.amp = QCheckBox('Использовать fp16 на CUDA')
        self.manual_params = QCheckBox('Своя конфигурация')
        self.fixed_params = HyperparameterEditor()
        self.fixed_params.trials.setValue(self.trials.value())
        self.fixed_params.trials.valueChanged.connect(self.trials.setValue)
        self.trials.valueChanged.connect(self.fixed_params.trials.setValue)
        self.fixed_params.strategy.currentIndexChanged.connect(self._update_command)
        self.fixed_params.autofill.clicked.connect(self._autofill)
        self.extra_args = QLineEdit()
        self.extra_args.setPlaceholderText('--boundary-space xy --boundary-weight 1.5')

        self.form.addRow('Режим', self.mode)
        self.form.addRow('Данные для подбора', self.dataset)
        self.form.addRow('Данные для финала', self.final_dataset)
        self.form.addRow('Каталог прогонов', self.runs_dir)
        self.form.addRow('Задачи', self.tasks)
        self.form.addRow('Целевой класс', self.target)
        self.form.addRow('Признаки', self.features)
        self.form.addRow('Имя запуска', self.run_name)
        self.form.addRow('Seed', self.seed)
        self.form.addRow('Trials', self.trials)
        self.form.addRow('Эпох на trial', self.epochs)
        self.form.addRow('Эпох финала', self.final_epochs)
        self.form.addRow('Точек в патче', self.patch_points)
        self.form.addRow('Патчей на сцену', self.patches_per_scene)
        self.form.addRow('Workers', self.workers)
        self.form.addRow('Loss', self.loss)
        self.form.addRow('Focal gamma', self.focal_gamma)
        self.form.addRow('Доля Lovász', self.lovasz_weight)
        self.form.addRow('Степень весов классов', self.class_weight_power)
        self.form.addRow('Баланс цель/фон', self.equibatch)
        self.form.addRow('Доля целевых патчей', self.target_fraction)
        self.form.addRow('Устройство', self.device)
        self.form.addRow('', self.amp)
        self.form.addRow('', self.manual_params)
        self.form.addRow(self.fixed_params)
        self.form.addRow('Доп. аргументы CLI', self.extra_args)

        for row in range(self.form.rowCount()):
            label_item = self.form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            label = label_item.widget() if label_item is not None else None
            if isinstance(label, QLabel):
                label.setObjectName('launchFormLabel')

        self.scroll = scroll = QScrollArea()
        scroll.setObjectName('launchFormScroll')
        scroll.viewport().setObjectName('launchFormViewport')
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(form_host)
        root.addWidget(scroll, 1)

        command_label = QLabel('Команда')
        command_label.setObjectName('sectionLabel')
        self.command_preview = QPlainTextEdit()
        self.command_preview.setObjectName('commandPreview')
        self.command_preview.setReadOnly(True)
        self.command_preview.setMaximumHeight(72 if available.height() < 740 else 112)
        root.addWidget(command_label)
        root.addWidget(self.command_preview)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton('Отмена')
        cancel.setObjectName('secondaryButton')
        cancel.clicked.connect(self.reject)
        start = QPushButton('Запустить')
        start.setObjectName('primaryButton')
        start.clicked.connect(self._start)
        buttons.addWidget(cancel)
        buttons.addWidget(start)
        root.addLayout(buttons)

        for widget in (
            self.mode,
            self.target,
            self.features,
            self.run_name,
            self.tasks,
            self.seed,
            self.trials,
            self.epochs,
            self.final_epochs,
            self.patch_points,
            self.patches_per_scene,
            self.workers,
            self.loss,
            self.focal_gamma,
            self.lovasz_weight,
            self.class_weight_power,
            self.equibatch,
            self.target_fraction,
            self.device,
            self.amp,
            self.manual_params,
            self.extra_args,
        ):
            signal = getattr(widget, 'currentTextChanged', None)
            if signal is None:
                signal = getattr(widget, 'textChanged', None)
            if signal is None:
                signal = getattr(widget, 'valueChanged', None)
            if signal is None:
                signal = getattr(widget, 'toggled', None)
            if signal is not None:
                signal.connect(self._update_command)
        self.dataset.changed.connect(self._update_command)
        self.final_dataset.changed.connect(self._update_command)
        self.runs_dir.changed.connect(self._update_command)
        self.target.currentTextChanged.connect(self._sync_run_name)
        self.features.currentTextChanged.connect(self._sync_run_name)
        self.mode.currentIndexChanged.connect(self._update_mode)
        self.manual_params.toggled.connect(self._update_mode)
        self.manual_params.toggled.connect(self._reveal_parameters)
        self.equibatch.toggled.connect(self.target_fraction.setEnabled)
        self._update_mode()
        self._update_command()

    @staticmethod
    def _spin(minimum: int, maximum: int, value: int) -> QSpinBox:
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setValue(value)
        widget.setGroupSeparatorShown(True)
        return widget

    @staticmethod
    def _double_spin(
        minimum: float,
        maximum: float,
        value: float,
        decimals: int,
    ) -> QDoubleSpinBox:
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setSingleStep(0.05)
        widget.setValue(value)
        return widget

    def mode_name(self) -> str:
        return str(self.mode.currentData())

    def _update_mode(self, *_args) -> None:
        single = self.mode_name() == 'single'
        for field in (self.target, self.features, self.run_name, self.manual_params):
            self.form.setRowVisible(field, single)
        manual = single and self.manual_params.isChecked()
        self.form.setRowVisible(self.fixed_params, manual)
        self.form.setRowVisible(self.trials, not manual)
        for field in (self.tasks, self.final_dataset, self.final_epochs):
            self.form.setRowVisible(field, not single)
        self._update_command()

    def _sync_run_name(self) -> None:
        self.run_name.setText(f'{self.target.currentText()}_{self.features.currentText()}')
        self.fixed_params.set_source('')

    def trial_count(self) -> int:
        if (
            self.mode_name() == 'single' and self.manual_params.isChecked()
            and self.fixed_params.strategy.currentData() == 'once'
        ):
            return 1
        return self.trials.value()

    def _reveal_parameters(self, checked: bool) -> None:
        if checked:
            QTimer.singleShot(0, self, self._scroll_to_parameters)

    def _scroll_to_parameters(self) -> None:
        if self.fixed_params.isVisible():
            # На небольшом экране начинаем с заголовка блока.
            bar = self.scroll.verticalScrollBar()
            bar.setValue(self.fixed_params.y() - 10)

    def _autofill(self) -> None:
        target = self.target.currentText()
        features = self.features.currentText()
        best = best_configuration(self._project_path(self.runs_dir.text()), target, features)
        if best is None:
            self.fixed_params.set_source(
                f'Нет подходящих прогонов для {target} · {features}. Поля оставлены без изменений.'
            )
            return
        score, name, params = best
        self.fixed_params.set_parameters(params, f'Параметры из «{name}» · F1 {score:.4f}')

    def _unused_name(self) -> str:
        base = f'{self.target.currentText()}_{self.features.currentText()}_custom'
        name = base
        root = self._project_path(self.runs_dir.text())
        suffix = 1
        while (root / name).exists() or (root / '.gui_configs' / f'{name}.fixed-params.json').exists():
            suffix += 1
            name = f'{base}_{suffix}'
        return name

    def restore_run(self, run: RunInfo) -> None:
        """Загрузить настройки обучения, оставив продолжение Optuna доступным."""
        self.target.setCurrentText(run.target)
        self.features.setCurrentText(run.features)
        self.runs_dir.setText(str(run.path.parent))
        self.run_name.setText(run.name)
        data = run.best.get('launch')
        data = run.best | data if isinstance(data, dict) else run.best
        if isinstance(data.get('data_dir'), str) and data['data_dir']:
            self.dataset.setText(str(self._project_path(data['data_dir'])))
        for key in ('seed', 'epochs', 'patch_points', 'patches_per_scene', 'workers'):
            if type(data.get(key)) is int and 0 <= data[key] <= 2**31 - 1:
                getattr(self, key).setValue(data[key])
        if isinstance(data.get('class_weight_power'), (int, float)):
            self.class_weight_power.setValue(data['class_weight_power'])
        if 'positive_fraction' in data:
            fraction = data['positive_fraction']
            self.equibatch.setChecked(isinstance(fraction, (int, float)))
            if self.equibatch.isChecked():
                self.target_fraction.setValue(fraction)
        self.amp.setChecked(data.get('amp') is True)
        loss = str(data.get('loss', 'ce'))
        if match := re.search(r'focal\(gamma=(\d+(?:\.\d+)?)\)', loss):
            self.focal_gamma.setValue(float(match[1]))
            self.loss.setCurrentText('focal')
            if lovasz := re.search(r'\+(\d+(?:\.\d+)?)\*lovasz', loss):
                self.loss.setCurrentText('focal_lovasz')
                self.lovasz_weight.setValue(float(lovasz[1]))
        options = {
            'boundary_fraction': '--boundary-patch-fraction',
            'boundary_weight': '--boundary-weight',
            'boundary_radius': '--boundary-radius',
            'boundary_space': '--boundary-space',
        }
        self.extra_args.setText(format_command([
            part for key, flag in options.items() if data.get(key) is not None
            for part in (flag, str(data[key]))
        ]))
        if data.get('params'):
            try:
                self.fixed_params.set_parameters(data['params'], f'Параметры из «{run.name}»')
            except (TypeError, ValueError) as error:
                self.fixed_params.set_source(f'Не удалось восстановить параметры. {error}')

    @staticmethod
    def _options(command: list[str]):
        """Разобрать обе формы опций argparse и сохранить исходные токены."""
        for i, token in enumerate(command):
            if not token.startswith('--'):
                continue
            flag, equals, value = token.partition('=')
            if equals:
                yield flag, value, [token]
            elif i + 1 < len(command) and not command[i + 1].startswith('--'):
                yield flag, command[i + 1], command[i:i + 2]
            else:
                yield flag, '', [token]

    def restore_command(self, command: list[str]) -> None:
        """Заполнить форму из запущенной команды Live, не выполняя её повторно."""
        options = list(self._options(command))
        flags = {arg: val for arg, val, _ in options}
        for key in ('target', 'features', 'loss'):
            if f'--{key}' in flags:
                getattr(self, key).setCurrentText(flags[f'--{key}'])
        if '--output-dir' in flags:
            output = self._project_path(flags['--output-dir'])
            self.run_name.setText(output.name)
            self.runs_dir.setText(str(output.parent))
        if '--data-dir' in flags:
            self.dataset.setText(str(self._project_path(flags['--data-dir'])))
        for key in ('seed', 'epochs', 'patch_points', 'patches_per_scene', 'workers', 'n_trials',
                    'focal_gamma', 'lovasz_weight', 'class_weight_power', 'equibatch_positive_fraction'):
            flag = '--' + key.replace('_', '-')
            if flag in flags:
                field = getattr(self, {'n_trials': 'trials', 'equibatch_positive_fraction': 'target_fraction'}.get(key, key))
                try:
                    field.setValue(type(field.value())(flags[flag]))
                except (ValueError, OverflowError):
                    continue
        self.equibatch.setChecked('--equibatch' in command)
        self.amp.setChecked('--amp' in command)
        self.extra_args.setText(format_command([
            part for flag, _, tokens in options
            if flag in ('--boundary-patch-fraction', '--boundary-weight', '--boundary-radius', '--boundary-space')
            for part in tokens
        ]))
        if '--fixed-params' in flags:
            path = self._project_path(flags['--fixed-params'])
            try:
                params = json.loads(path.read_text(encoding='utf-8-sig'))
                self.fixed_params.set_parameters(params, f'Параметры из «{path.name}»')
                self.fixed_params.strategy.setCurrentIndex(int(self.trials.value() > 1))
                self.manual_params.setChecked(True)
            except (OSError, TypeError, ValueError) as error:
                self.fixed_params.set_source(f'Не удалось восстановить параметры. {error}')

    def _tasks(self) -> list[str]:
        return [value for value in self.tasks.text().split() if value]

    def _project_path(self, text: str) -> Path:
        # QProcess запускает обучение в каталоге проекта, который может отличаться
        # от рабочего каталога GUI. JSON должен быть записан по тому же пути.
        return (self.context.project_root or Path.cwd()) / Path(text).expanduser()

    def output_directory(self) -> Path:
        return self._project_path(self.runs_dir.text()) / self.run_name.text().strip()

    def fixed_params_path(self) -> Path:
        safe_name = self.run_name.text().strip() or 'run'
        return self._project_path(self.runs_dir.text()) / '.gui_configs' / f'{safe_name}.fixed-params.json'

    def _training_arguments(self) -> list[str]:
        arguments = [
            '--seed',
            str(self.seed.value()),
            '--n-trials',
            str(self.trial_count()),
            '--epochs',
            str(self.epochs.value()),
            '--patch-points',
            str(self.patch_points.value()),
            '--patches-per-scene',
            str(self.patches_per_scene.value()),
            '--workers',
            str(self.workers.value()),
            '--loss',
            self.loss.currentText(),
            '--focal-gamma',
            f'{self.focal_gamma.value():g}',
            '--lovasz-weight',
            f'{self.lovasz_weight.value():g}',
            '--class-weight-power',
            f'{self.class_weight_power.value():g}',
        ]
        if self.equibatch.isChecked():
            arguments.extend(
                (
                    '--equibatch',
                    '--equibatch-positive-fraction',
                    f'{self.target_fraction.value():g}',
                )
            )
        if self.amp.isChecked():
            arguments.append('--amp')
        return arguments

    def command(self) -> list[str]:
        root = self.context.project_root
        python = self.context.python_executable()
        if root is None or python is None:
            return []
        if self.mode_name() == 'single':
            command = [
                str(python),
                str(root / 'hpo_pointnet.py'),
                '--data-dir',
                self.dataset.text(),
                '--output-dir',
                str(self.output_directory()),
                '--target',
                self.target.currentText(),
                '--features',
                self.features.currentText(),
                *self._training_arguments(),
            ]
            if self.manual_params.isChecked():
                command.extend(('--fixed-params', str(self.fixed_params_path())))
        else:
            command = [
                str(python),
                str(root / 'run_all.py'),
                '--tasks',
                *self._tasks(),
                '--data',
                self.dataset.text(),
                '--runs',
                self.runs_dir.text(),
                '--final-epochs',
                str(self.final_epochs.value()),
                *self._training_arguments(),
            ]
            if 'final' in self._tasks():
                command.extend(('--final-data', self.final_dataset.text()))
        command.extend(parse_extra_arguments(self.extra_args.text()))
        return command

    def display_command(self) -> str:
        try:
            rendered = format_command(self.command())
        except ValueError as error:
            return f'Ошибка в дополнительных аргументах: {error}'
        device = self.device.currentData()
        if device == 'auto' or not rendered:
            return rendered
        value = '' if device == 'cpu' else '0'
        if os.name == 'nt':
            return f'set "CUDA_VISIBLE_DEVICES={value}" && {rendered}'
        return f'CUDA_VISIBLE_DEVICES={shlex.quote(value)} {rendered}'

    def _update_command(self, *_args) -> None:
        self.command_preview.setPlainText(self.display_command())

    def _loss_description(self) -> str:
        loss = self.loss.currentText()
        if loss == 'ce':
            return 'ce'
        result = f'focal(gamma={self.focal_gamma.value():g})'
        if loss == 'focal_lovasz':
            weight = self.lovasz_weight.value()
            result = f'(1-{weight:g})*{result}+{weight:g}*lovasz'
        return result

    def _expected_compatibility(self) -> dict[str, object]:
        extras = {key: value for key, value, _ in self._options(parse_extra_arguments(self.extra_args.text()))}

        def option(flag: str, default: str) -> str:
            value = extras.get(flag, default)
            if not value:
                raise ValueError(f'после {flag} нужно значение')
            return value

        boundary_fraction = float(option('--boundary-patch-fraction', '0'))
        boundary_weight = float(option('--boundary-weight', '1'))
        boundary_enabled = boundary_fraction > 0 or boundary_weight > 1
        return {
            'data_dir': self.dataset.text(),
            'seed': self.seed.value(),
            'epochs': self.epochs.value(),
            'target': self.target.currentText(),
            'features': self.features.currentText(),
            'patch_points': self.patch_points.value(),
            'patches_per_scene': self.patches_per_scene.value(),
            'loss': self._loss_description(),
            'class_weight_power': self.class_weight_power.value(),
            'positive_fraction': (
                self.target_fraction.value()
                if self.equibatch.isChecked()
                else None
            ),
            'boundary_fraction': boundary_fraction,
            'boundary_weight': boundary_weight,
            'boundary_radius': float(option('--boundary-radius', '0.5')) if boundary_enabled else None,
            'boundary_space': option('--boundary-space', 'xyz') if boundary_enabled else None,
        }

    def _validate(self) -> str | None:
        root = self.context.project_root
        python = self.context.python_executable()
        if root is None:
            return 'сначала выберите проект'
        if python is None:
            return 'нет .venv311; подготовьте ML-окружение в разделе «Окружение»'
        script = root / ('hpo_pointnet.py' if self.mode_name() == 'single' else 'run_all.py')
        if not script.is_file():
            return f'не найден скрипт: {script}'
        dataset = self._project_path(self.dataset.text())
        if not dataset.is_dir():
            return f'не найдены данные для подбора: {dataset}'
        runs = self._project_path(self.runs_dir.text())
        if runs.exists() and not runs.is_dir():
            return f'путь прогонов не является папкой: {runs}'
        try:
            extras = parse_extra_arguments(self.extra_args.text())
        except ValueError as error:
            return f'неверные дополнительные аргументы: {error}'
        duplicate = sorted(
            flag
            for flag in STRUCTURED_FLAGS
            if flag in extras or any(value.startswith(flag + '=') for value in extras)
        )
        if duplicate:
            return 'эти аргументы уже заданы полями формы: ' + ', '.join(duplicate)

        if self.mode_name() == 'single':
            name = self.run_name.text().strip()
            if name in {'.', '..'} or not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
                return 'имя запуска может содержать только латиницу, цифры, ., _ и -'
            if self.manual_params.isChecked():
                try:
                    self.fixed_params.parameters()
                except (TypeError, ValueError) as error:
                    return f'Гиперпараметры модели. {error}'
                if self.output_directory().exists():
                    return EXISTING_STUDY
            try:
                expected = self._expected_compatibility()
            except (IndexError, ValueError) as compatibility_error:
                return f'неверные аргументы обучения: {compatibility_error}'
            differences = launch_compatibility_differences(self.output_directory(), expected, root)
            if differences:
                return 'нельзя продолжить исследование:\n• ' + '\n• '.join(differences)
        else:
            tasks = self._tasks()
            invalid = [value for value in tasks if value not in RUN_ALL_TASKS]
            if not tasks:
                return 'укажите хотя бы одну задачу'
            if invalid:
                return 'неизвестные задачи: ' + ', '.join(invalid)
            if len(set(tasks)) != len(tasks):
                return 'задачи не должны повторяться'
            if 'final' in tasks:
                final_data = self._project_path(self.final_dataset.text())
                if not final_data.is_dir():
                    return f'не найдены данные для финала: {final_data}'
                conflicts = sorted(runs.glob('final_*')) + sorted(runs.glob('*.params.json')) if runs.is_dir() else []
                if conflicts:
                    shown = '\n• '.join(str(path) for path in conflicts[:8])
                    return 'финальный прогон не перезаписывает существующие артефакты:\n• ' + shown
        return None

    def _configure_environment(self, process) -> None:
        environment = QProcessEnvironment.systemEnvironment()
        device = self.device.currentData()
        if device == 'cpu':
            environment.insert('CUDA_VISIBLE_DEVICES', '')
        elif device == 'cuda':
            environment.insert('CUDA_VISIBLE_DEVICES', '0')
        environment.insert('PYTHONUNBUFFERED', '1')
        environment.insert('PYTHONIOENCODING', 'utf-8')
        process.process.setProcessEnvironment(environment)

    def _write_launch_metadata(self, command: list[str]) -> None:
        root = self.context.project_root
        if root is None:
            return
        payload = {
            'command': command,
            'display_command': self.display_command(),
            'device': self.device.currentData(),
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'mode': self.mode_name(),
        }
        if self.mode_name() == 'single':
            output = self.output_directory()
            if not output.is_dir():
                return
            path = output / 'studio.json'
            if path.exists():
                path = output / f'studio-continue-{time.strftime("%Y%m%d-%H%M%S")}.json'
        else:
            path = self._project_path(self.runs_dir.text()) / '.studio_launches' / f'{time.strftime("%Y%m%d-%H%M%S")}.json'
        try:
            write_json_exclusive(path, payload)
        except (OSError, FileExistsError):
            pass

    def _start(self) -> None:
        root = self.context.project_root
        error = self._validate()
        if error == EXISTING_STUDY:
            name = self._unused_name()
            answer = QMessageBox.question(self, 'Нужен новый запуск', f'{error}\n\nЗадать имя «{name}»?')
            if answer == QMessageBox.StandardButton.Yes:
                self.run_name.setText(name)
                self.scroll.ensureWidgetVisible(self.run_name)
            return
        if root is None or error is not None:
            QMessageBox.warning(self, 'Запуск невозможен', error or 'Проект не выбран')
            return
        runs = self._project_path(self.runs_dir.text())
        try:
            runs.mkdir(parents=True, exist_ok=True)
            if self.mode_name() == 'single' and self.manual_params.isChecked():
                write_json_exclusive(self.fixed_params_path(), self.fixed_params.parameters())
        except (OSError, TypeError, ValueError) as fixed_error:
            QMessageBox.warning(self, 'Не удалось подготовить запуск', str(fixed_error))
            return
        command = self.command()
        process_name = self.run_name.text().strip() if self.mode_name() == 'single' else 'Сценарий ' + ' '.join(self._tasks())
        process = self.context.processes.create(
            process_name,
            command[0],
            command[1:],
            root,
        )
        self._configure_environment(process)
        self.context.link_runs(runs)
        process.start()
        QTimer.singleShot(1200, self, lambda: self._write_launch_metadata(command))
        self.process_started.emit(process)
        self.accept()


class TestModelDialog(QDialog):
    process_started = Signal(object)

    def __init__(
        self,
        context: StudioContext,
        scene: Path | None = None,
        checkpoint: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.context = context
        self.setWindowTitle('Тестирование модели')
        self.resize(720, 430)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 22)
        root.setSpacing(14)
        title = QLabel('Тестирование модели')
        title.setObjectName('dialogTitle')
        root.addWidget(title)
        form = QFormLayout()
        self.checkpoint = PathField(
            str(checkpoint or ''),
            directory=False,
            file_filter='Модели PyTorch (*.pt);;Все файлы (*)',
        )
        self.scene = PathField(
            str(scene or ''),
            directory=False,
            file_filter='Сцены NumPy (*.npy);;Все файлы (*)',
        )
        default_out = (
            context.project_root / 'tests' if context.project_root is not None else Path()
        )
        self.output = PathField(str(default_out))

        self.tag = QLineEdit(self._new_tag())
        self.tag.setToolTip('Для повторного теста очистите поле, чтобы получить новый тег.')
        form.addRow('Модель', self.checkpoint)
        form.addRow('Сцена', self.scene)
        form.addRow('Папка результатов', self.output)
        form.addRow('Тег', self.tag)
        root.addLayout(form)
        self.command_preview = QPlainTextEdit()
        self.command_preview.setObjectName('commandPreview')
        self.command_preview.setReadOnly(True)
        self.command_preview.setMaximumHeight(100)
        root.addWidget(self.command_preview)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton('Отмена')
        cancel.setObjectName('secondaryButton')
        cancel.clicked.connect(self.reject)
        start = QPushButton('Запустить тест')
        start.setObjectName('primaryButton')
        start.clicked.connect(self._start)
        buttons.addWidget(cancel)
        buttons.addWidget(start)
        root.addLayout(buttons)
        for field in (self.checkpoint, self.scene, self.output):
            field.changed.connect(self._update_command)
        self.tag.textChanged.connect(self._tag_changed)
        self._update_command()

    def _new_tag(self) -> str:
        from predict_scene import prediction_tag

        self._auto_tag = prediction_tag()
        return self._auto_tag

    def _tag_changed(self, value: str) -> None:
        if not value:
            self.tag.setPlaceholderText(self._new_tag())
        self._update_command()

    def command(self) -> list[str]:
        root = self.context.project_root
        python = self.context.python_executable()
        if root is None or python is None:
            return []

        def project_path(field: PathField) -> str:
            return str(root / Path(field.text()).expanduser()) if field.text() else ''

        return [
            str(python),
            str(BASE_DIR / 'predict_scene.py'),
            '--checkpoint',
            project_path(self.checkpoint),
            '--scene',
            project_path(self.scene),
            '--out-dir',
            project_path(self.output),
            '--tag',
            self.tag.text() or self._auto_tag,
        ]

    def _update_command(self, *_args) -> None:
        try:
            self.command_preview.setPlainText(format_command(self.command()))
        except RuntimeError as error:
            self.command_preview.setPlainText(str(error))

    def _start(self) -> None:
        root = self.context.project_root
        try:
            command = self.command()
        except RuntimeError as error:
            QMessageBox.warning(self, 'Проверьте пути', str(error))
            return
        if root is None:
            QMessageBox.warning(self, 'Проект не выбран', 'Сначала выберите проект.')
            return
        if not command:
            QMessageBox.warning(
                self,
                'Не готово ML-окружение',
                'Создайте .venv311 с помощью run_all.cmd перед запуском теста.',
            )
            return
        from predict_scene import check_prediction_paths

        fields = dict(zip(command[2::2], command[3::2]))
        try:
            for label, key in (('Модель', '--checkpoint'), ('Сцена', '--scene')):
                if not Path(fields[key]).is_file():
                    QMessageBox.warning(self, f'{label} не найдена', fields[key])
                    return
            if not fields['--out-dir']:
                raise ValueError('Укажите папку результатов.')
            output = Path(fields['--out-dir'])
            check_prediction_paths(output, [Path(fields['--scene'])], fields['--tag'])
            output.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, 'Невозможно сохранить результаты', str(error))
            return
        process = self.context.processes.create(
            f'test:{Path(self.scene.text()).stem}',
            command[0],
            command[1:],
            root,
        )
        process.start()
        self.process_started.emit(process)
        self.accept()

