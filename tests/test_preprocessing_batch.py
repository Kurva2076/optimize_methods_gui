import time
from pathlib import Path

import numpy as np
from lib.pipeline import FileProcessingResult
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel

import workers
from popups.preprocessing_info_popup import PreprocessingInfoPopup
from screens.preprocessing import PreprocessingScreen
from workers import OptimizationWorker


def _process(files, output, resume=False):
    results = []
    failures = []
    finished = []
    worker = OptimizationWorker(tuple(files), str(output), resume)
    worker.file_processed.connect(
        lambda result, elapsed, reused: results.append((result, reused))
    )
    worker.failed.connect(failures.append)
    worker.finished.connect(lambda: finished.append(True))
    worker.run()
    assert bool(finished) != bool(failures)
    return results, failures


def _scene(path: Path, seed=3):
    rng = np.random.default_rng(seed)
    xyz = np.c_[rng.choice([2, 2, 2, 5, 6], 500), rng.standard_normal((500, 3))]
    np.savetxt(path, xyz, fmt=['%d', '%.5f', '%.5f', '%.5f'])


def test_resume_verifies_source_and_export_with_real_pipeline(tmp_path):
    source = tmp_path / 'сцена 1.xyz'
    output = tmp_path / 'Данные'
    _scene(source)
    results, errors = _process([source], output, True)
    assert not errors and results[0][0].success
    assert not results[0][1]
    result = output / 'сцена 1_cleaned.npy'
    assert np.load(result, allow_pickle=False).shape[1] == 9
    results, _ = _process([source], output, True)
    assert results[0][1]
    # Повреждение при том же размере не должно пройти проверку.
    result.write_bytes(bytes(result.stat().st_size))
    results, _ = _process([source], output, True)
    assert results[0][0].success and not results[0][1]
    assert np.load(result, allow_pickle=False).shape[1] == 9
    _scene(source, seed=4)
    results, _ = _process([source], output, True)
    assert results[0][0].success and not results[0][1]
    results, _ = _process([source], output)
    assert results[0][0].success and not results[0][1]


def test_bad_input_does_not_break_remaining_files(tmp_path):
    bad = tmp_path / 'bad.xyz'
    bad.write_text('broken')
    good = tmp_path / 'ok.xyz'
    _scene(good)
    output = tmp_path / 'out'
    results, failures = _process([bad, good], output)
    assert not failures
    assert results[0][0].error and results[1][0].success
    assert sorted(output.iterdir()) == [output / 'ok_cleaned.npy']


def test_failed_export_preserves_original_and_stops(tmp_path, monkeypatch):
    def interrupted(source, staging, **_):
        (staging / 'a_cleaned.npy').write_bytes(b'partial')
        return FileProcessingResult(source, False, error='disk full')

    monkeypatch.setattr(workers, '_process_file', interrupted)
    output = tmp_path / 'old'
    output.mkdir()
    original = output / 'a_cleaned.npy'
    original.write_bytes(b'previous')
    results, failures = _process([tmp_path / 'a.xyz', tmp_path / 'b.xyz'], output)
    assert not results
    assert 'disk full' in failures[0]
    assert original.read_bytes() == b'previous'
    assert list(output.iterdir()) == [original]


def test_manifest_progress_and_selection_for_508_rows(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    inputs = tmp_path / 'исходники'
    inputs.mkdir()
    output = tmp_path / 'results'
    paths = [inputs / f'scene_{i:03}.xyz' for i in range(508)]
    for path in [*paths, inputs / 'old_cleaned.npy']:
        path.touch()
    screen = PreprocessingScreen()
    screen.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    screen.resize(1280, 720)
    screen.show()
    screen.load_directory(str(inputs))
    screen.load_output_directory(str(output))
    assert screen.file_table.rowCount() == 508
    screen.file_table.cellClicked.emit(0, 4)
    screen.file_table.cellClicked.emit(0, 4)
    assert screen.file_table.rowCount() == 506
    screen.file_table.setCurrentCell(225, 0)
    app.processEvents()
    original = screen.file_table.currentItem()
    scroll = screen.file_table.verticalScrollBar().value()
    calls = []

    def export(source, staging, **_):
        calls.append(source)
        path = staging / f'{source.stem}_cleaned.npy'
        path.write_bytes(b'done')
        return FileProcessingResult(source, True, output_path=path)

    monkeypatch.setattr(workers, '_process_file', export)
    monkeypatch.setattr(screen, '_show_message', lambda *_: None)
    (inputs / 'new.xyz').touch()
    values = []
    screen.progress_bar.valueChanged.connect(values.append)
    screen.start_optimization()
    assert screen.is_busy()
    screen.remove_file(paths[2])
    screen.load_directory(str(output))
    screen.load_output_directory(str(inputs))
    assert 'scene_002.xyz' in screen.status_desc.text()
    deadline = time.monotonic() + 30
    while screen._thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert screen._thread is None and not screen.is_busy()
    assert calls == paths[2:]
    assert len(list(output.glob('*.npy'))) == 506
    assert not (output / 'scene_000_cleaned.npy').exists()
    assert not (output / 'scene_001_cleaned.npy').exists()
    assert values == sorted(values) and values[-1] == 100
    assert '506 из 506' in screen.status_desc.text()
    assert screen.file_table.currentItem() is original
    assert screen.file_table.verticalScrollBar().value() == scroll
    assert all(screen.file_table.item(i, 3).text() != '—' for i in range(506))
    screen.close()
    screen.deleteLater()


def test_large_report_builds_only_selected_scene():
    app = QApplication.instance() or QApplication([])
    files = [{'file_name': f'{i}.xyz', 'rows_loaded': i} for i in range(508)]
    popup = PreprocessingInfoPopup(files, selected='195.xyz')
    assert popup.selector.count() == 508
    assert popup.findChild(QLabel, 'infoFileName').text() == '195.xyz'
    popup.selector.setCurrentIndex(507)
    app.processEvents()
    assert popup.details.itemAt(0).widget().findChild(QLabel, 'infoFileName').text() == '507.xyz'
    assert popup.details.count() == 1
    popup.deleteLater()
