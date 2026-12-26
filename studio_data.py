"""Файловая модель ML Studio.

Модуль намеренно не хранит собственную базу данных: источником правды остаются
каталоги проекта, как и в приложении команды тестирования.
"""

from __future__ import annotations

import csv
import filecmp
import json
import re
import shutil
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_MARKER = 'hpo_pointnet.py'


@dataclass(frozen=True, slots=True)
class SceneInfo:
    path: Path
    points: int
    columns: int
    bytes_on_disk: int
    modified_ns: int = 0


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    path: Path
    scenes: tuple[SceneInfo, ...]
    rejected: tuple[str, ...] = ()

    @property
    def points(self) -> int:
        return sum(scene.points for scene in self.scenes)

    @property
    def bytes_on_disk(self) -> int:
        return sum(scene.bytes_on_disk for scene in self.scenes)


@dataclass(frozen=True, slots=True)
class RunInfo:
    path: Path
    name: str
    target: str = ''
    features: str = ''
    best_f1: float | None = None
    best_iou: float | None = None
    baseline_f1: float | None = None
    status: str = 'Не запускался'
    trials: tuple[dict[str, str], ...] = field(default_factory=tuple)
    best: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ArtifactInfo:
    path: Path
    category: str
    run_name: str = ''
    source: str = 'Прогон'
    target: str = ''
    features: str = ''
    f1: float | None = None
    bytes_on_disk: int = 0
    modified_ns: int = 0
    relative_path: Path | None = None

    @property
    def title(self) -> str:
        if self.source == 'Live':
            match = re.fullmatch(r'(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)-\d+-.+', self.path.stem)
            if match:
                year, month, day, hour, minute, second = match.groups()
                return f'{day}.{month}.{year} · {hour}:{minute}:{second}'
        if self.source == 'Встроенная':
            return self.path.parent.name
        if self.source == 'Импорт':
            return self.path.name
        short = self.relative_path or Path(self.path.name)
        if self.category == 'Модели' and short == Path('best_model.pt'):
            return self.run_name
        name = {'report.md': 'Отчёт', 'data_summary.md': 'Данные'}.get(short.name, short.name)
        return ' / '.join((*short.parts[:-1], name))


def is_project(path: str | Path) -> bool:
    root = Path(path).expanduser()
    return root.is_dir() and (root / PROJECT_MARKER).is_file()


def human_bytes(size: int) -> str:
    value = float(size)
    for suffix in ('Б', 'КБ', 'МБ', 'ГБ', 'ТБ'):
        if value < 1024.0 or suffix == 'ТБ':
            precision = 0 if suffix == 'Б' else 1
            return f'{value:.{precision}f} {suffix}'.replace('.', ',')
        value /= 1024.0
    return f'{size} Б'


def human_count(value: int) -> str:
    if value >= 1_000_000:
        return f'{value / 1_000_000:.1f} млн'.replace('.', ',')
    if value >= 1_000:
        return f'{value / 1_000:.1f} тыс.'.replace('.', ',')
    return str(value)


def npy_shape(path: str | Path) -> tuple[int, ...]:
    """Прочитать форму массива без загрузки точек в оперативную память."""
    array = np.load(Path(path), mmap_mode='r', allow_pickle=False)
    try:
        if array.dtype.kind not in 'iuf':
            raise ValueError('ожидается числовой массив')
        return tuple(int(value) for value in array.shape)
    finally:
        mmap = getattr(array, '_mmap', None)
        if mmap is not None:
            mmap.close()


def read_dataset(directory: Path, *, previous: DatasetInfo | None = None) -> DatasetInfo:
    """Читаем только заголовки NPY. Плоские массивы прогнозов не являются сценами."""
    cached = {s.path: s for s in previous.scenes} if previous else {}
    scenes = []
    rejected = []
    for path in sorted(directory.glob('*.npy')):
        try:
            stat = path.stat()
            old = cached.get(path)
            if old and (old.modified_ns, old.bytes_on_disk) == (stat.st_mtime_ns, stat.st_size):
                scenes.append(old)
                continue
            shape = npy_shape(path)
            if len(shape) != 2 or shape[0] <= 0 or shape[1] < 4:
                raise ValueError('ожидается непустая таблица [класс, X, Y, Z, …]')
            scenes.append(SceneInfo(path, shape[0], shape[1], stat.st_size, stat.st_mtime_ns))
        except (OSError, ValueError, EOFError, AttributeError) as error:
            rejected.append(f'{path.name} — {error}')
    return DatasetInfo(directory, tuple(scenes), tuple(rejected))


def dataset_directories(root: Path, linked: Iterable[Path] = ()) -> list[Path]:
    folders = [*linked, *sorted(root.glob('exports*'))]
    return list(dict.fromkeys(path.resolve() for path in folders if path.is_dir()))


def scan_datasets(root: str | Path, linked: Iterable[Path] = ()) -> list[DatasetInfo]:
    directories = dataset_directories(Path(root).expanduser().resolve(), linked)
    return [dataset for path in directories if (dataset := read_dataset(path)).scenes]


def evenly_spaced_scenes(
    scenes: Iterable[SceneInfo],
    count: int,
) -> tuple[SceneInfo, ...]:
    """Выбрать сцены равномерно по всему датасету."""
    values = tuple(scenes)
    if not values:
        return ()
    if count <= 0:
        raise ValueError('Число сцен должно быть больше нуля.')
    if count >= len(values):
        return values
    if count == 1:
        return (values[0],)
    indexes = [round(index * (len(values) - 1) / (count - 1)) for index in range(count)]
    return tuple(values[index] for index in indexes)


def create_mini_dataset(
    dataset: DatasetInfo,
    count: int,
    *,
    progress: Callable[[int, int, Path], bool | None] | None = None,
) -> Path:
    """Атомарно создать ``<dataset>_mini`` без перезаписи.

    ``progress(done, total, path)`` может вернуть ``False`` для отмены.
    Сначала файлы пишутся во временный каталог, поэтому ошибка не
    оставит неполную мини-копию с конечным именем.
    """
    selected = evenly_spaced_scenes(dataset.scenes, count)
    target = dataset.path.with_name(f'{dataset.path.name}_mini')
    if target.exists():
        raise FileExistsError(f'Каталог уже существует: {target}')

    temporary = target.with_name(f'.{target.name}.tmp-{uuid.uuid4().hex}')
    temporary.mkdir(parents=False, exist_ok=False)
    try:
        total = len(selected)
        for done, scene in enumerate(selected, 1):
            shutil.copy2(scene.path, temporary / scene.path.name)
            if progress is not None and progress(done, total, scene.path) is False:
                raise InterruptedError('Создание мини-копии отменено.')
        temporary.replace(target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _first_number(value: Any, keys: Iterable[str]) -> float | None:
    wanted = {key.casefold() for key in keys}
    if isinstance(value, dict):
        for key, nested in value.items():
            if key.casefold() in wanted and isinstance(nested, (int, float)):
                return float(nested)
        for nested in value.values():
            found = _first_number(nested, wanted)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _first_number(nested, wanted)
            if found is not None:
                return found
    return None


def _first_text(value: Any, keys: Iterable[str]) -> str:
    wanted = {key.casefold() for key in keys}
    if isinstance(value, dict):
        for key, nested in value.items():
            if key.casefold() in wanted and isinstance(nested, str):
                return nested
        for nested in value.values():
            found = _first_text(nested, wanted)
            if found:
                return found
    return ''


def read_trials(path: Path) -> tuple[dict[str, str], ...]:
    if not path.is_file():
        return ()
    try:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return tuple(dict(row) for row in csv.DictReader(stream))
    except (OSError, UnicodeError, csv.Error):
        return ()


def scan_runs(root: str | Path, runs_directory: str | Path | None = None) -> list[RunInfo]:
    project = Path(root).expanduser().resolve()
    runs_root = (
        Path(runs_directory).expanduser().resolve()
        if runs_directory is not None
        else project / 'runs'
    )
    if not runs_root.is_dir():
        return []

    result: list[RunInfo] = []
    for path in sorted(entry for entry in runs_root.iterdir() if entry.is_dir()):
        best = _read_json(path / 'best.json')
        trials = read_trials(path / 'trials.csv')
        if not best and not trials and not (path / 'study.db').exists():
            continue

        target = _first_text(best, ('target',))
        features = _first_text(best, ('features', 'feature_set'))
        best_f1 = _first_number(best, ('f1', 'best_f1', 'value'))
        best_iou = _first_number(best, ('iou', 'best_iou'))
        baseline = _first_number(best, ('baseline_f1', 'baseline'))

        states = [row.get('state', '').upper() for row in trials]
        if any(state in {'RUNNING', 'WAITING'} for state in states):
            status = 'Выполняется'
        elif trials and any(state == 'COMPLETE' for state in states):
            status = 'Завершён'
        elif trials and all(state in {'FAIL', 'PRUNED'} for state in states):
            status = 'Ошибка'
        elif best:
            status = 'Завершён'
        else:
            status = 'Остановлен'

        result.append(
            RunInfo(
                path=path,
                name=path.name,
                target=target,
                features=features,
                best_f1=best_f1,
                best_iou=best_iou,
                baseline_f1=baseline,
                status=status,
                trials=trials,
                best=best,
            )
        )
    return result


def _model_metadata(
    path: Path, trials: dict[Path, dict[int, dict[str, str]]],
) -> tuple[str, str, float | None]:
    """Метаданные конкретного файла, без загрузки PyTorch и десериализации весов."""
    config = path.with_suffix('.json')
    if path.name == 'best_model.pt':
        config = path.with_name('best.json')
    best = _read_json(config)
    validation = best.get('val')
    score = best.get('f1', best.get('best_f1'))
    if score is None and isinstance(validation, dict):
        score = validation.get('f1')
    if type(score) not in (int, float) or not 0 <= score <= 1:
        score = None
    target = _first_text(best, ('target',))
    features = _first_text(best, ('features', 'feature_set'))
    match = re.fullmatch(r'trial_(\d+)', path.parent.name)
    if path.name == 'best.pt' and match:
        # best.json в корне относится только к победителю. Для остальных
        # испытаний используем их собственные файлы и строку по номеру.
        run = path.parent.parent
        if run not in trials:
            trials[run] = {
                int(row['number']): row for row in read_trials(run / 'trials.csv')
                if (row.get('number') or '').isdecimal()
            }
        row = trials[run].get(int(match[1]), {})
        config = _read_json(path.with_name('config.json'))
        target = target or _first_text(config, ('target',)) or row.get('target') or ''
        features = features or _first_text(config, ('features', 'feature_set')) or row.get('features') or ''
        if score is None:
            try:
                score = float(row.get('f1'))
            except (TypeError, ValueError):
                metrics = _read_json(path.with_name('metrics.json')).get('best')
                score = metrics.get('f1') if isinstance(metrics, dict) else None
            if type(score) not in (int, float) or not 0 <= score <= 1:
                score = None
    return target, features, score


def _run_files(directory: Path, *, custom: bool):
    if not custom:
        yield from directory.rglob('*')
        return
    # Пользователь может выбрать даже домашнюю папку. Читаем только прогоны и сводки.
    for name in ('report.md', 'run_all.log'):
        yield directory / name
    markers = ('best.json', 'study.db', 'trials.csv', 'best_model.pt', 'studio.json')
    for folder in directory.glob('*'):
        if folder.is_dir() and any((folder / name).is_file() for name in markers):
            yield from folder.rglob('*')


def scan_artifacts(
    root: str | Path, *, include_bundled: bool = False, extra_runs: Iterable[Path] = (),
) -> list[ArtifactInfo]:
    """Один обход каталогов. Совпадающие имена в разных папках не являются дублями."""
    project = Path(root).expanduser().resolve()
    artifacts: list[ArtifactInfo] = []
    trials: dict[Path, dict[int, dict[str, str]]] = {}
    roots = (project / 'runs', *extra_runs)
    categories = {'.md': 'Документы', '.pt': 'Модели', '.log': 'Логи'}

    def add(path: Path, run: str, relative: Path, source: str = 'Прогон') -> None:
        category = categories.get(path.suffix.lower())
        if not category or not path.is_file():
            return
        try:
            stat = path.stat()
        except OSError:
            return
        target, features, f1 = _model_metadata(path, trials) if category == 'Модели' else ('', '', None)
        artifacts.append(ArtifactInfo(
            path, category, run, source, target, features, f1, stat.st_size, stat.st_mtime_ns, relative,
        ))

    duplicate_names = set()
    if len(roots) > 1:
        seen = set()
        for directory in roots:
            names = {p.name for p in directory.glob('*') if p.is_dir()}
            duplicate_names.update(seen & names)
            seen.update(names)
    for runs_root in roots:
        subroots = [r for r in roots if r != runs_root and r.is_relative_to(runs_root)]
        for path in sorted(_run_files(runs_root, custom=runs_root != roots[0])):
            if any(path.is_relative_to(nested) for nested in subroots):
                continue
            if path.suffix.lower() not in categories:
                continue
            parts = path.relative_to(runs_root).parts
            run = parts[0] if len(parts) > 1 else 'Сводный отчёт'
            relative = Path(*parts[1:]) if len(parts) > 1 else Path(path.name)
            # write_best копирует веса лучшего trial в корень прогона.
            if path.name == 'best.pt' and len(parts) == 3 and parts[1].startswith('trial_'):
                final = runs_root / run / 'best_model.pt'
                try:
                    if final.is_file() and filecmp.cmp(path, final, shallow=False):
                        continue
                except OSError:
                    pass  # Во время записи не скрывать потенциально уникальный файл.
            if run in duplicate_names or (run == 'Сводный отчёт' and runs_root != roots[0]):
                run = f'{run} · {runs_root}'
            add(path, run, relative)

    for path in sorted((project / '.studio_logs').glob('*.log'), reverse=True):
        # Имена задаёт ManagedProcess._open_log, в том числе для запусков без runs/.
        name = path.stem.split('-', 3)
        add(path, name[3] if len(name) == 4 else 'Live', Path(path.name), 'Live')
    for path in sorted((project / 'models').glob('*.pt')):
        add(path, 'Импортированные', Path(path.name), 'Импорт')
    if include_bundled:
        bundled = Path(__file__).resolve().parent / 'assets' / 'fusion'
        for path in sorted(bundled.glob('*/best_model.pt')):
            add(path, path.parent.name, Path(path.name), 'Встроенная')
    return artifacts


def read_text_preview(path: Path, limit: int = 200_000) -> str:
    """Ограничить размер предпросмотра, сохранив итог работы и конец лога."""
    try:
        with path.open('rb') as stream:
            data = stream.read(limit + 1)
            if len(data) <= limit:
                return data.decode('utf-8', errors='replace')
            head = data[:limit // 2].decode('utf-8', errors='ignore')
            stream.seek(-(limit - limit // 2), 2)
            tail = stream.read(limit - limit // 2).decode('utf-8', errors='ignore')
            return f'{head}\n\n… Середина файла скрыта в предпросмотре …\n\n{tail}'
    except OSError as error:
        return f'Не удалось прочитать файл: {error}'

