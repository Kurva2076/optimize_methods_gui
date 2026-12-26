import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from lib.pipeline import FileProcessingResult, _process_file
from PySide6.QtCore import QObject, Signal, Slot

# Меняем при смене алгоритма или параметров экспорта. Не переиспользуем результаты
# другой версии, даже когда входной файл не менялся.
_PIPELINE = '0a797a32-normal'


def _digest(path: Path) -> bytes:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').digest()


def _process_xyz(source: Path, staging: Path) -> FileProcessingResult:
    # Закреплённая версия lib принимает в публичном API только целый каталог
    # (включая NPY). Нужен её же обработчик одного файла из выбранного списка.
    result = _process_file(source, staging, verbose=False, debug=False)
    if result.success:
        # Файл становится виден загрузчику датасета только после полной записи.
        temporary = result.output_path
        destination = staging.parent / temporary.name
        temporary.replace(destination)
        result.output_path = destination
    elif any(staging.iterdir()) or staging.name in (result.error or ''):
        # lib превращает исключения np.save в текст. При сбое записи не продолжаем
        # тратить время на следующие сцены и не заменяем предыдущий целый результат.
        raise OSError(f'Ошибка записи {source.name}: {result.error}')
    return result


class OptimizationWorker(QObject):
    file_processed = Signal(object, float, bool)
    finished = Signal()
    failed = Signal(str)

    def __init__(
        self,
        files: tuple[Path, ...],
        output_dir: str,
        resume: bool = False,
    ) -> None:
        super().__init__()
        self.files = files
        self.output_dir = Path(output_dir)
        self.resume = resume

    @Slot()
    def run(self) -> None:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.output_dir, prefix='.pc-') as tmp:
                if self.resume:
                    with closing(sqlite3.connect(self.output_dir / '.pointcloud-progress.sqlite')) as db:
                        db.execute(
                            'CREATE TABLE IF NOT EXISTS completed ('
                            'name TEXT PRIMARY KEY, version TEXT, source BLOB, output BLOB)'
                        )
                        columns = {row[1] for row in db.execute('PRAGMA table_info(completed)')}
                        if 'details' not in columns:
                            db.execute('ALTER TABLE completed ADD COLUMN details TEXT')
                        # Проверить право записи до первого экспорта, не изменяя строки
                        # и не удерживая блокировку на время обработки облака.
                        try:
                            with db:
                                db.execute('UPDATE completed SET details = details WHERE 0')
                        except sqlite3.Error as error:
                            raise OSError(f'Журнал продолжения недоступен для записи: {error}') from error
                        self._run_files(Path(tmp), db)
                else:
                    self._run_files(Path(tmp), None)
        except Exception as error:  # noqa: BLE001 — граница QThread, разблокируем GUI
            self.failed.emit(str(error))
        else:
            self.finished.emit()

    def _run_files(self, staging: Path, db: sqlite3.Connection | None) -> None:
        for path in self.files:
            started_at = time.perf_counter()
            if db is not None:
                # Только при явном выборе продолжения читаем файлы для проверки.
                # Одного имени, даты или размера недостаточно для неполного NPY.
                try:
                    source_hash = _digest(path)
                except OSError as error:
                    result = FileProcessingResult(path, False, error=str(error))
                    self.file_processed.emit(result, time.perf_counter() - started_at, False)
                    continue
                previous = db.execute(
                    'SELECT output, details FROM completed WHERE name=? AND version=? AND source=?',
                    (path.name, _PIPELINE, source_hash),
                ).fetchone()
                output = self.output_dir / f'{path.stem}_cleaned.npy'
                if previous and output.is_file() and _digest(output) == previous[0]:
                    # Старые журналы содержат только хеши. Не подменяем
                    # отсутствующие в них измерения нулями.
                    result = FileProcessingResult(path, True, output_path=output)
                    if previous[1]:
                        try:
                            info = json.loads(previous[1])
                            result = FileProcessingResult(path, True, output_path=output, **info)
                        except (TypeError, ValueError):
                            pass
                    self.file_processed.emit(result, time.perf_counter() - started_at, True)
                    continue

            result = _process_xyz(path, staging)
            # После replace результат уже на диске, даже если журнал недоступен.
            self.file_processed.emit(result, time.perf_counter() - started_at, False)
            if db is not None and result.success:
                details = {
                    key: value for key, value in vars(result).items()
                    if key not in ('input_path', 'success', 'output_path')
                }
                try:
                    with db:
                        db.execute(
                            'INSERT OR REPLACE INTO completed (name, version, source, output, details) VALUES (?, ?, ?, ?, ?)',
                            (path.name, _PIPELINE, source_hash, _digest(result.output_path), json.dumps(details)),
                        )
                except (sqlite3.Error, OSError, TypeError, ValueError) as error:
                    raise OSError(
                        f'Файл {result.output_path.name} сохранён. Не удалось обновить журнал продолжения: {error}'
                    ) from error
