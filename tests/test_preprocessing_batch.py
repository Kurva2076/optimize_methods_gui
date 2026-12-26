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


def test_manifest_progress_and_selection_for_508_rows(tmp_path, monkeypatch, wait_for_ui):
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
    wait_for_ui(lambda: not screen._preparing)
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


def test_directory_preparation_is_async_and_late_results_are_discarded(tmp_path, monkeypatch, wait_for_ui):
    from threading import Event, get_ident

    from screens import preprocessing

    app = QApplication.instance() or QApplication([])
    started, release = Event(), Event()
    gui_thread = get_ident()
    read = preprocessing._input_files
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    (old / 'old.xyz').touch()
    (new / 'new.XYZ').touch()

    def delayed(directory):
        assert get_ident() != gui_thread
        if directory == str(old):
            started.set()
            release.wait(5)
        return read(directory)

    monkeypatch.setattr(preprocessing, '_input_files', delayed)
    screen = PreprocessingScreen()
    try:
        screen.load_directory(str(old))
        wait_for_ui(started.is_set)
        assert not screen.optimize_button.isEnabled() and 'Подготовка' in screen.status_title.text()
        screen.load_directory(str(new))
    finally:
        release.set()
    wait_for_ui(lambda: not screen._preparing)
    assert screen.optimize_button.isEnabled()
    assert screen.all_files == [new / 'new.XYZ']
    screen.load_directory(str(tmp_path / 'missing'))
    wait_for_ui(lambda: not screen._preparing)
    assert not screen.all_files and 'Не удалось' in screen.status_title.text()
    screen.deleteLater()
    app.processEvents()


def test_resumed_files_keep_details_and_separate_counts(tmp_path, wait_for_ui):
    app = QApplication.instance() or QApplication([])
    source = tmp_path / 'input'
    source.mkdir()
    output = tmp_path / 'results'
    file = source / 'one.xyz'
    _scene(file)
    results, errors = _process([file], output, True)
    assert not errors
    original = results[0][0].to_dict()
    screen = PreprocessingScreen()
    screen.resume_box.setChecked(True)
    for count in (1, 2):
        if count == 2:
            _scene(source / 'two.xyz', seed=9)
        screen.load_directory(str(source))
        screen.load_output_directory(str(output))
        wait_for_ui(lambda: not screen._preparing)
        screen.start_optimization()
        wait_for_ui(lambda: screen._thread is None)
        assert screen.additional_info_button.isEnabled()
        assert len(screen.preprocessing_info) == count
        entry = screen.preprocessing_info[0]
        assert entry['reused'] and entry['rows_loaded'] == original['rows_loaded']
        assert entry['filters_result'] == original['filters_result']
        assert f'Сохранено {count-1}' in screen.status_desc.text()
        assert 'Уже готово 1' in screen.status_desc.text()
        popup = PreprocessingInfoPopup(screen.preprocessing_info)
        assert popup.findChild(QLabel, 'infoFileName').text() == file.name
        popup.deleteLater()
    screen.deleteLater()
    app.processEvents()


def test_legacy_journal_still_reuses_verified_output(tmp_path):
    import sqlite3
    from contextlib import closing

    output = tmp_path / 'results'
    output.mkdir()
    file = tmp_path / 'one.xyz'
    _scene(file)
    result = output / 'one_cleaned.npy'
    np.save(result, np.ones((3, 9)))
    with closing(sqlite3.connect(output / '.pointcloud-progress.sqlite')) as db:
        db.execute('CREATE TABLE completed(name TEXT PRIMARY KEY, version TEXT, source BLOB, output BLOB)')
        db.execute('INSERT INTO completed VALUES (?, ?, ?, ?)',
                   (file.name, workers._PIPELINE, workers._digest(file), workers._digest(result)))
        db.commit()
    entries, errors = _process([file], output, True)
    assert not errors and entries[0][1]
    assert entries[0][0].input_points is None


def test_journal_failure_after_export_counts_saved_file(tmp_path, wait_for_ui):
    import sqlite3
    from contextlib import closing

    app = QApplication.instance() or QApplication([])
    inputs, output = tmp_path / 'input', tmp_path / 'output'
    inputs.mkdir()
    output.mkdir()
    for name in ('first.xyz', 'next.xyz'):
        _scene(inputs / name)
    # Отказ до вставки записи срабатывает на всех ОС, в том числе у администратора.
    with closing(sqlite3.connect(output / '.pointcloud-progress.sqlite')) as db:
        db.execute('CREATE TABLE completed(name TEXT PRIMARY KEY, version TEXT, source BLOB, output BLOB, details TEXT)')
        db.execute("CREATE TRIGGER blocked BEFORE INSERT ON completed BEGIN SELECT RAISE(ABORT, 'readonly'); END")
        db.commit()

    screen = PreprocessingScreen()
    screen.load_directory(str(inputs))
    screen.load_output_directory(str(output))
    wait_for_ui(lambda: not screen._preparing)
    screen.resume_box.setChecked(True)
    screen.start_optimization()
    wait_for_ui(lambda: screen._thread is None)
    assert np.load(output / 'first_cleaned.npy', allow_pickle=False).shape[1] == 9
    assert not (output / 'next_cleaned.npy').exists()
    assert screen.status_title.text() == 'Обработка остановлена'
    message = screen.status_desc.text()
    assert 'Обработано 1 из 2 · Сохранено 1' in message
    assert 'first_cleaned.npy' in message and 'журнал' in message and 'readonly' in message
    assert 'next.xyz' not in message and screen.progress_bar.value() == 50
    assert screen.file_table.item(1, 3).text() == '—'
    screen.deleteLater()
    app.processEvents()


def test_statistics_selects_failed_file_and_shows_its_error(tmp_path, wait_for_ui, monkeypatch):
    app = QApplication.instance() or QApplication([])
    inputs = tmp_path / 'input'
    inputs.mkdir()
    _scene(inputs / 'a.xyz')
    (inputs / 'b.xyz').write_text('broken')
    screen = PreprocessingScreen()
    screen.load_directory(str(inputs))
    screen.load_output_directory(str(tmp_path / 'output'))
    wait_for_ui(lambda: not screen._preparing)
    screen.start_optimization()
    wait_for_ui(lambda: screen._thread is None)
    assert 'Обработано 2 из 2 · Сохранено 1 · Ошибок 1' in screen.status_desc.text()
    displayed = []

    def inspect(popup):
        displayed.append((popup.findChild(QLabel, 'infoFileName').text(),
                          popup.findChild(QLabel, 'infoFileError').text()))

    monkeypatch.setattr(PreprocessingInfoPopup, 'exec', inspect)
    screen.file_table.setCurrentCell(1, 0)
    screen.additional_info_button.click()
    assert displayed == [('b.xyz', screen.file_table.item(1, 3).toolTip())]
    screen.deleteLater()
    app.processEvents()


def test_output_or_selection_change_clears_previous_statistics(tmp_path, wait_for_ui):
    app = QApplication.instance() or QApplication([])
    inputs = tmp_path / 'input'
    inputs.mkdir()
    _scene(inputs / 'a.xyz')
    (inputs / 'b.xyz').write_text('broken')
    screen = PreprocessingScreen()
    screen.load_directory(str(inputs))
    screen.load_output_directory(str(tmp_path / 'output'))
    wait_for_ui(lambda: not screen._preparing)
    for change in ('folder', 'list'):
        screen.start_optimization()
        wait_for_ui(lambda: screen._thread is None)
        assert screen.progress_bar.value() == 100
        assert screen.additional_info_button.isEnabled()
        assert screen.file_table.item(1, 3).toolTip()
        if change == 'folder':
            screen.load_output_directory(str(tmp_path / 'output2'))
        else:
            screen.remove_file(inputs / 'a.xyz')
            assert screen.file_table.rowCount() == 1
        assert screen.progress_bar.value() == 0
        assert screen.status_title.text() == 'Ожидает запуска'
        assert not screen.additional_info_button.isEnabled()
        assert not screen.preprocessing_info
        for row in range(screen.file_table.rowCount()):
            assert screen.file_table.item(row, 3).text() == '—'
            assert not screen.file_table.item(row, 3).toolTip()
    assert (tmp_path / 'output' / 'a_cleaned.npy').exists()
    screen.deleteLater()
    app.processEvents()


def test_read_only_journal_stops_before_replacing_existing_output(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    source = tmp_path / 'first.xyz'
    _scene(source)
    output = tmp_path / 'result'
    output.mkdir()
    existing = output / 'first_cleaned.npy'
    existing.write_bytes(b'preserve')
    connect = sqlite3.connect
    with closing(connect(output / '.pointcloud-progress.sqlite')) as db:
        db.execute('CREATE TABLE completed(name TEXT PRIMARY KEY, version TEXT, source BLOB, output BLOB, details TEXT)')

    def read_only(path):
        connection = connect(path)
        connection.execute('PRAGMA query_only=ON')
        return connection

    monkeypatch.setattr(workers.sqlite3, 'connect', read_only)
    results, errors = _process([source], output, True)
    assert not results and 'Журнал продолжения' in errors[0]
    assert existing.read_bytes() == b'preserve'
