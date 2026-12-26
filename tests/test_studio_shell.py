import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

import screens.studio as studio_screen
import studio_widgets
from resources import apply_application_style
from screens.studio import EnvironmentPage
from studio_context import StudioContext
from studio_environment import EnvironmentStatus
from studio_theme import apply_studio_theme, stylesheet_for
from studio_widgets import StudioSidebar


def test_gpu_poll_does_not_open_windows_console(monkeypatch) -> None:
    create_no_window = 0x08000000
    captured: dict[str, object] = {}

    class Result:
        returncode = 0
        stdout = '37\n'

    def fake_run(*_args, **kwargs):
        captured.update(kwargs)
        return Result()

    monkeypatch.setattr(
        studio_widgets.subprocess,
        'CREATE_NO_WINDOW',
        create_no_window,
        raising=False,
    )
    monkeypatch.setattr(studio_widgets.subprocess, 'run', fake_run)

    assert studio_widgets._gpu_percent() == 37.0
    assert captured['creationflags'] == create_no_window


def test_windows_cpu_percent_uses_system_time_deltas(monkeypatch) -> None:
    samples = iter(((1000, 400), (1100, 440)))
    monkeypatch.setattr(studio_widgets.os, 'name', 'nt')
    monkeypatch.setattr(
        studio_widgets,
        '_windows_cpu_times',
        lambda: next(samples),
    )
    monkeypatch.setattr(studio_widgets, '_windows_cpu_previous', None)

    assert studio_widgets._cpu_percent() is None
    assert studio_widgets._cpu_percent() == 60.0


def test_cpu_percent_keeps_load_average_method_on_macos(monkeypatch) -> None:
    monkeypatch.setattr(studio_widgets.os, 'name', 'posix')
    monkeypatch.setattr(
        studio_widgets.os,
        'getloadavg',
        lambda: (1.5, 1.0, 0.5),
        raising=False,
    )
    monkeypatch.setattr(studio_widgets.os, 'cpu_count', lambda: 3)

    assert studio_widgets._cpu_percent() == 50.0


def _settings(tmp_path: Path) -> QSettings:
    return QSettings(str(tmp_path / 'studio.ini'), QSettings.Format.IniFormat)


def _project(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / 'hpo_pointnet.py').write_text('# marker\n', encoding='utf-8')
    return path


def test_context_persists_recent_favorites_and_theme(tmp_path: Path) -> None:
    context = StudioContext(settings=_settings(tmp_path))
    first = _project(tmp_path / 'first')
    second = _project(tmp_path / 'second')
    theme_spy = QSignalSpy(context.theme_changed)

    assert context.set_project(first)
    assert (first / 'predict_scene.py').is_file()
    assert 'model=dict(' in (first / 'predict_scene.py').read_text(encoding='utf-8')
    assert context.set_project(second)
    assert context.recent_projects == [second.resolve(), first.resolve()]
    assert context.set_favorite(first)
    assert context.favorite_projects == [first.resolve()]
    assert context.toggle_favorite(first)
    assert context.favorite_projects == []

    context.remove_recent(first)
    assert context.recent_projects == [second.resolve()]
    context.set_theme('dark')
    assert context.theme == 'dark'
    assert theme_spy.count() == 1

    restored = StudioContext(settings=_settings(tmp_path))
    assert restored.project_root == second.resolve()
    assert restored.theme == 'dark'


def test_dark_stylesheet_is_a_complete_application_overlay() -> None:
    dark = stylesheet_for('dark')
    light = stylesheet_for('light')

    assert 'QWidget#studioWorkspace' in light
    assert '#0B1220' in dark
    assert len(dark) > len(light)


def test_sidebar_counts_project_entities_and_shows_running_process(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    apply_application_style(app)
    context = StudioContext(settings=_settings(tmp_path))
    root = _project(tmp_path / 'project')
    dataset = root / 'exports_small'
    dataset.mkdir()
    (dataset / 'scene_001_cleaned.npy').write_bytes(b'placeholder')
    run = root / 'runs' / 'ground_xyz'
    run.mkdir(parents=True)
    (run / 'best.json').write_text('{}', encoding='utf-8')
    assert context.set_project(root)

    sidebar = StudioSidebar(context)
    assert sidebar.buttons['datasets'].text() == 'Датасеты · 1'
    assert sidebar.buttons['runs'].text() == 'Запуски · 1'
    assert sidebar.project_path.toolTip() == str(root.resolve())
    assert not sidebar.project_path.wordWrap()

    process = context.processes.create(
        'smoke',
        sys.executable,
        ['-c', 'import time; time.sleep(0.8)'],
        root,
    )
    process.start()
    QTest.qWait(150)
    sidebar.update_processes()
    assert not sidebar.process_panel.isHidden()
    assert sidebar.process_list_layout.count() == 1

    process.process.kill()
    process.process.waitForFinished(1000)
    sidebar.deleteLater()
    apply_studio_theme('light', app)


def test_environment_page_checks_in_background(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    context = StudioContext(settings=_settings(tmp_path))
    root = _project(tmp_path / 'project')
    assert context.set_project(root)

    def slow_check(_root):
        # Заметная задержка позволяет отделить реальную блокировку
        # GUI от одноразовой инициализации шрифтов Qt на macOS.
        time.sleep(0.6)
        return EnvironmentStatus(None, None, None, None, None, None, None, False, 'нет среды')

    monkeypatch.setattr(studio_screen, 'inspect_environment', slow_check)
    started = time.monotonic()
    page = EnvironmentPage(context)
    assert page._check_thread is None
    page.refresh()
    elapsed = time.monotonic() - started

    assert elapsed < 0.45
    assert page.python_value.text() == 'Проверка…'
    deadline = time.monotonic() + 3.0
    while (
        page._check_thread is not None
        and page._check_thread.isRunning()
        and time.monotonic() < deadline
    ):
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert page.venv_value.text() == 'Требует настройки'
    page.deleteLater()
    app.processEvents()


@pytest.mark.skipif(
    sys.platform != 'win32' or os.environ.get('MLSTUDIO_TEST_INSTALL') != '1',
    reason='Отдельный тест на Windows со скачиванием Python и PyTorch',
)
def test_windows_install_button(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    context = StudioContext(settings=_settings(tmp_path))
    root = _project(tmp_path / 'Проект ML')
    assert context.set_project(root)
    cache = tmp_path / 'cache'
    monkeypatch.setenv('LOCALAPPDATA', str(cache))
    monkeypatch.setenv('PATH', str(Path(os.environ['SystemRoot']) / 'System32'))
    assert not shutil.which('python.exe') and not shutil.which('py.exe')
    for action in ('information', 'warning'):
        monkeypatch.setattr(studio_screen.QMessageBox, action, lambda *args: print(*args[1:]))
    page = EnvironmentPage(context)
    page.refresh()

    def wait_for(predicate, seconds=90):
        deadline = time.monotonic() + seconds
        while not predicate():
            assert time.monotonic() < deadline, page.commands.toPlainText()
            app.processEvents()
            time.sleep(0.02)

    wait_for(lambda: page._check_thread is None)
    assert page.install_button.isEnabled() and not page._last_status.ready
    page.install_button.click()
    first = page.installer.process
    assert first and not page.install_button.isEnabled()
    page.refresh()
    assert not page.install_button.isEnabled()
    wait_for(lambda: not first.is_running() and page._check_thread is None, 900)
    print(''.join(first.log))
    assert first.status_key == 'complete'
    assert page._last_status.ready, page._last_status
    assert page._last_status.python_version.startswith('3.11.')
    assert '=== Downloading Python' in ''.join(first.log)
    assert list(cache.glob('PointCloud/Python/*/python.exe'))

    # The second run must use the existing interpreter, even with no download access.
    monkeypatch.setenv('PIP_NO_INDEX', '1')
    monkeypatch.setenv('HTTPS_PROXY', 'http://127.0.0.1:1')
    second = page.installer.start()
    wait_for(lambda: not second.is_running() and page._check_thread is None, 180)
    assert second.status_key == 'complete', ''.join(second.log)
    assert '=== Downloading Python' not in ''.join(second.log)
    assert page._last_status.ready
    page.deleteLater()
    app.processEvents()
