"""Проверка внешнего ML-процесса из собранного GUI на тестовом проекте."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PySide6.QtCore import QSettings

from resources import BASE_DIR
from studio_context import StudioContext
from studio_dialogs import TestModelDialog
from studio_environment import environment_python


def check_prediction(project: Path) -> None:
    python = environment_python(project)
    if not python.is_file():
        raise FileNotFoundError(python)
    with TemporaryDirectory(dir=project, prefix='ML проверка ') as tmp:
        work = Path(tmp)
        context = StudioContext(settings=QSettings(str(work / 'test.ini'), QSettings.Format.IniFormat))
        context.project_root = project
        # Использовать тот же диалог, команду и QProcess, что и при тесте из «Датасетов».
        scene = work / 'scene_015_cleaned.npy'
        grid = np.indices((64, 64), dtype=np.float32).reshape(2, -1).T
        np.save(scene, np.column_stack((np.full(len(grid), 2), grid, grid[:, 0] * 0.01)))
        model = BASE_DIR / 'assets' / 'fusion' / 'ground' / 'best_model.pt'
        dialog = TestModelDialog(context, scene=scene, checkpoint=model)
        dialog.output.setText(str(work))
        started = []
        dialog.process_started.connect(started.append)
        dialog._start()
        job = started[0]
        if job.is_running() and not job.process.waitForFinished(240_000):
            job.process.kill()
            job.process.waitForFinished()
            raise TimeoutError('Тест встроенной модели не завершился')
        if job.status_key != 'complete':
            raise RuntimeError(job.log_text())
        tag = dialog.tag.text()
        report = json.loads((work / f'scenes__{tag}.json').read_text(encoding='utf-8'))
        prediction = np.load(work / f'{scene.stem}__{tag}.npy', allow_pickle=False)
        if (report['model']['target'] != 'ground' or report['done'] != 1
                or report['scenes'][0]['points'] != len(grid) or prediction.shape != (len(grid),)
                or not np.isin(prediction, [0, 1]).all()):
            raise ValueError('Некорректный результат теста встроенной модели')
