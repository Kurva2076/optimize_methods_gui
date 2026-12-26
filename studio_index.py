"""Общий снимок файлов проекта и чтение без блокировки потока Qt."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot

from studio_data import (
    ArtifactInfo,
    DatasetInfo,
    dataset_directories,
    read_dataset,
    scan_artifacts,
)


class _Reply(QObject):
    done = Signal(object, str)


class _Read(QRunnable):
    def __init__(self, function, reply):
        super().__init__()
        self.function = function
        self.reply = reply

    def run(self):
        try:
            result = self.function()
        except Exception as error:  # noqa: BLE001 — передаём исключения из рабочего потока в GUI
            self.reply.done.emit(None, str(error) or type(error).__name__)
        else:
            self.reply.done.emit(result, '')


class LatestRead(QObject):
    """На каждый канал приходится одно текущее чтение и максимум один ожидающий запрос."""

    ready = Signal(object)
    failed = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self._reply = _Reply()
        self._reply.done.connect(self._finish)
        self.busy = False
        self._pending = None
        self._discard = False

    def cancel(self):
        self._pending = None
        self._discard = True

    def start(self, function, *args):
        if self.busy:
            self._pending = partial(function, *args)
            self._discard = True
            return
        self.busy = True
        self._discard = False
        QThreadPool.globalInstance().start(_Read(partial(function, *args), self._reply))

    @Slot(object, str)
    def _finish(self, result, error):
        self.busy = False
        if self._pending:
            fn, self._pending = self._pending, None
            self.start(fn)
        elif not self._discard:
            if error:
                self.failed.emit(error)
            else:
                self.ready.emit(result)


@dataclass(frozen=True)
class Snapshot:
    root: Path | None = None
    datasets: tuple[DatasetInfo, ...] = ()
    models: tuple[ArtifactInfo, ...] = ()
    reports: tuple[tuple[Path, int], ...] = ()
    artifacts: tuple[ArtifactInfo, ...] = ()


def _scan(root, linked, directories, previous):
    if not root:
        return Snapshot()
    cached = {info.path: info for info in previous.datasets}
    datasets = []
    for path in dataset_directories(root, linked):
        info = read_dataset(path, previous=cached.get(path))
        if info.scenes:
            datasets.append(info)
    reports = []
    candidates = set((root / 'tests').rglob('scenes__*.json'))
    for directory in directories:
        candidates.update(directory.glob('*/pred/scenes__*.json'))
    for path in sorted(candidates):
        try:
            reports.append((path, path.stat().st_mtime_ns))
        except FileNotFoundError:
            continue
    reports.sort(key=lambda entry: entry[1], reverse=True)
    artifacts = tuple(scan_artifacts(root, include_bundled=True, extra_runs=directories[1:]))
    # Встроенные модели в «Тестировании» добавляются с русскими именами.
    models = tuple(a for a in artifacts if a.category == 'Модели' and a.source != 'Встроенная')
    return Snapshot(root, tuple(datasets), models, tuple(reports), artifacts)


class ProjectIndex(QObject):
    changed = Signal()
    started = Signal()
    failed = Signal(str)

    def __init__(self, context):
        super().__init__(context)
        self.context = context
        self.snapshot = Snapshot()
        self._job = LatestRead(self)
        self._job.ready.connect(self._accept)
        self._job.failed.connect(self.failed)
        self._last_scan = 0.0
        self._key = None

    @property
    def busy(self):
        return self._job.busy

    def invalidate(self, *_):
        if self._key is not None:
            self.refresh(force=True)

    def refresh(self, *, force=False, seed=None):
        root = self.context.project_root
        key = root, tuple(self.context.linked_datasets), self.context.run_directories
        if key == self._key and not force and (self.busy or time.monotonic() - self._last_scan < 3):
            return
        self._key = key
        previous = self.snapshot if root == self.snapshot.root else Snapshot()
        if seed:
            previous = replace(previous, datasets=(*previous.datasets, seed))
        self.started.emit()
        self._job.start(_scan, *key, previous if not force else Snapshot())
        if self.snapshot.root != root:
            self.snapshot = Snapshot(root)
            self.changed.emit()

    @Slot(object)
    def _accept(self, snapshot):
        self._last_scan = time.monotonic()
        if self.snapshot != snapshot:
            self.snapshot = snapshot
        self.changed.emit()
