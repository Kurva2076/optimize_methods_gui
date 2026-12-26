"""Индекс сцен, быстрая навигация и переход из списка моделей в тесты."""

import os
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

import main_window
import studio_data
import studio_index
from studio_context import StudioContext


def project(root):
    folder = root / 'exports'
    folder.mkdir(parents=True)
    (root / 'hpo_pointnet.py').touch()
    for i in range(3):
        data = np.arange(90, dtype=np.float32).reshape(-1, 9)
        data[:, 0] = 2
        np.save(folder / f'{i}_cleaned.npy', data)
    return folder


def test_new_project_supersedes_background_scan(tmp_path, monkeypatch, wait_for_ui):
    app = QApplication.instance() or QApplication([])
    first = project(tmp_path / 'old')
    second = project(tmp_path / 'новый проект')
    context = StudioContext(settings=QSettings(str(tmp_path / 'test.ini'), QSettings.Format.IniFormat))
    context.set_project(first.parent)
    started, release = Event(), Event()
    original = studio_index.read_dataset

    def slow(path, **kwargs):
        if path == first:
            started.set()
            assert release.wait(5)
        return original(path, **kwargs)

    monkeypatch.setattr(studio_index, 'read_dataset', slow)
    context.index.refresh()
    try:
        wait_for_ui(started.is_set)
        context.set_project(second.parent)
        assert not context.index.snapshot.datasets
    finally:
        release.set()
    wait_for_ui(lambda: not context.index.busy)
    assert [d.path for d in context.index.snapshot.datasets] == [second]
    app.processEvents()


def test_shared_index_selection_and_test_shortcut(tmp_path, monkeypatch, wait_for_ui):
    app = QApplication.instance() or QApplication([])
    root = tmp_path / 'project'
    folder = project(root)
    checkpoint = root / 'models' / 'особая модель.pt'
    checkpoint.parent.mkdir()
    checkpoint.touch()
    context = StudioContext(settings=QSettings(str(tmp_path / 'test.ini'), QSettings.Format.IniFormat))
    context.set_project(root)
    monkeypatch.setattr(main_window, 'StudioContext', lambda parent: context)
    reads = []
    original = studio_data.npy_shape

    def count(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(studio_data, 'npy_shape', count)
    window = main_window.MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(1280, 720)
    window.show()
    try:
        pages = window.studio_pages
        page = pages['datasets']
        window.show_studio_section('datasets')
        wait_for_ui(lambda: page.scene_model.rowCount() == 3)
        page.scene_table.setCurrentIndex(page.scene_model.index(2, 0))
        wait_for_ui(lambda: page._preview_thread is None)
        assert page.canvas.cloud.path.name == '2_cleaned.npy'
        cloud = page.canvas.cloud
        for section in ('testing', 'fusion', 'preprocessing', 'datasets'):
            window.sidebar.buttons[section].click()
            app.processEvents()
        assert page.canvas.cloud is cloud
        assert page.scene_table.currentIndex().row() == 2
        assert len(reads) == 3
        assert pages['fusion'].source.count() == 3
        assert pages['testing'].dataset_combo.count() == 1
        window.show_studio_section('artifacts')
        artifacts = pages['artifacts']
        wait_for_ui(lambda: not context.index.busy)
        artifacts.tabs.button(1).click()
        app.processEvents()
        assert artifacts.models.rowCount() == 6
        output = os.environ.get('MLSTUDIO_SCREENSHOTS')
        if output:
            Path(output).mkdir(parents=True, exist_ok=True)
            for theme in ('light', 'dark'):
                context.set_theme(theme)
                app.processEvents()
                assert window.grab().save(str(Path(output) / f'{theme}-models.png'))
        artifacts.test_button.click()
        assert window.stack.currentWidget() is pages['testing']
        assert pages['testing'].model_combo.currentData() == str(checkpoint)
        window.show_studio_section('datasets')
        (folder / '2_cleaned.npy').unlink()
        page._rescan()
        wait_for_ui(lambda: not context.index.busy and page._preview_thread is None)
        assert page.scene_model.rowCount() == 2
        assert page.canvas.cloud.path.name == '0_cleaned.npy'
        assert pages['fusion'].source.count() == 2
        assert pages['testing'].model_combo.currentData() == str(checkpoint)
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_navigation_during_processing_keeps_input_locked(tmp_path, monkeypatch, wait_for_ui):
    import workers

    app = QApplication.instance() or QApplication([])
    context = StudioContext(settings=QSettings(str(tmp_path / 'test.ini'), QSettings.Format.IniFormat))
    folder = project(tmp_path / 'project')
    context.set_project(folder.parent)
    inputs = tmp_path / 'input'
    inputs.mkdir()
    (inputs / 'a.xyz').touch()
    started, release = Event(), Event()

    def delayed(path, staging):
        started.set()
        release.wait(5)
        return workers.FileProcessingResult(path, True)

    monkeypatch.setattr(workers, '_process_xyz', delayed)
    monkeypatch.setattr(main_window, 'StudioContext', lambda parent: context)
    window = main_window.MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    screen = window.preprocessing_screen
    messages = []
    monkeypatch.setattr(screen, '_show_message', lambda *args: messages.append(args))
    try:
        screen.load_directory(str(inputs))
        screen.load_output_directory(str(folder))
        wait_for_ui(lambda: not screen._preparing)
        screen.start_optimization()
        wait_for_ui(started.is_set)
        window.sidebar.buttons['artifacts'].click()
        assert window.stack.currentWidget() is window.studio_pages['artifacts']
        assert screen.is_busy() and not screen.optimize_button.isEnabled()
        assert not screen.drop_zone.isEnabled()
    finally:
        release.set()
        wait_for_ui(lambda: screen._thread is None and not context.index.busy)
        window.close()
        window.deleteLater()
        app.processEvents()
    assert not messages


def test_dataset_forced_rescan_same_timestamp_and_size(tmp_path, wait_for_ui):
    from screens.studio import DatasetsPage

    app = QApplication.instance() or QApplication([])
    folder = project(tmp_path)
    context = StudioContext(settings=QSettings(str(tmp_path / 'test.ini'), QSettings.Format.IniFormat))
    context.set_project(tmp_path)
    page = DatasetsPage(context)
    page.refresh()
    wait_for_ui(lambda: page.canvas.cloud is not None and page._preview_thread is None)
    path = folder / '0_cleaned.npy'
    stat = path.stat()
    arr = np.load(path)
    arr[:, 0] = 6
    np.save(path, arr)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    page._rescan()
    wait_for_ui(lambda: not context.index.busy and page._preview_thread is None)
    assert np.all(page.canvas.cloud.classes == 6)
    page.deleteLater()
    app.processEvents()


def test_dataset_first_row_selection_does_not_reset_scroll(tmp_path, wait_for_ui):
    from screens.studio import DatasetsPage

    app = QApplication.instance() or QApplication([])
    folder = project(tmp_path)
    for i in range(100):
        np.save(folder / f'more_{i}.npy', np.zeros((2, 4)))
    context = StudioContext(settings=QSettings(str(tmp_path / 'test.ini'), QSettings.Format.IniFormat))
    context.set_project(tmp_path)
    page = DatasetsPage(context)
    page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    page.resize(1180, 680)
    page.show()
    page.refresh()
    wait_for_ui(lambda: page.canvas.cloud is not None and page._preview_thread is None)
    bar = page.scene_table.verticalScrollBar()
    bar.setValue(20)
    assert bar.value() == 20
    np.save(folder / 'z.npy', np.zeros((2, 4)))
    page._rescan()
    wait_for_ui(lambda: not context.index.busy and page._preview_thread is None)
    app.processEvents()
    assert page.scene_table.currentIndex().row() == 0
    assert bar.value() == 20
    page.close()
    page.deleteLater()
    app.processEvents()
