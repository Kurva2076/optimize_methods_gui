"""Навигация по артефактам, источники и асинхронный предпросмотр."""

import json
from pathlib import Path
from threading import Event

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from screens import artifacts
from studio_context import StudioContext
from studio_data import scan_artifacts


def project(root):
    root.mkdir(exist_ok=True)
    (root / 'hpo_pointnet.py').touch()
    settings = QSettings(str(root / 'test.ini'), QSettings.Format.IniFormat)
    context = StudioContext(settings=settings)
    assert context.set_project(root)
    return context


def test_scan_de_duplicates_only_identical_checkpoints_and_keeps_all_paths(tmp_path: Path):
    run = tmp_path / 'runs' / 'Первый'
    for i, contents in enumerate([b'win', b'new']):
        trial = run / f'trial_{i:04d}'
        trial.mkdir(parents=True)
        (trial / 'best.pt').write_bytes(contents)
        (trial / 'train.log').write_text('training')
    (run / 'best_model.pt').write_bytes(b'win')
    (run / 'best.json').write_text(json.dumps({'target': 'ground', 'features': 'xyz', 'val': {'f1': 0}}))
    (tmp_path / '.studio_logs').mkdir()
    (tmp_path / '.studio_logs' / '20261219-130212-123456-Первый.log').touch()
    second = tmp_path / 'runs' / 'Второй'
    second.mkdir()
    (second / 'best_model.pt').write_bytes(b'win')
    (second / 'best.json').write_text('{')
    entries = scan_artifacts(tmp_path)
    assert {e.title for e in entries if e.category == 'Логи'} == {
        'trial_0000 / train.log', 'trial_0001 / train.log', '19.12.2026 · 13:02:12',
    }
    models = {e.title: e for e in entries if e.category == 'Модели'}
    assert set(models) == {'Первый', 'Второй', 'trial_0001 / best.pt'}
    assert models['Первый'].f1 == 0
    assert models['Второй'].f1 is None
    assert (run / 'trial_0000' / 'best.pt').is_file()


def test_tabs_keep_selected_file_and_route_checkpoint(tmp_path, monkeypatch, wait_for_ui):
    app = QApplication.instance() or QApplication([])
    context = project(tmp_path)
    for name in ('a', 'b'):
        run = tmp_path / 'runs' / name
        run.mkdir(parents=True)
        (run / 'report.md').write_text(f'# {name}')
        (run / 'data_summary.md').write_text(f'### {name}')
    model = tmp_path / 'models' / 'Модель.pt'
    model.parent.mkdir()
    model.touch()
    paths = []
    opened = []
    monkeypatch.setattr(artifacts, 'open_in_file_manager', opened.append)
    page = artifacts.AdvancedArtifactsPage(context)
    page.refresh()
    page.test_model_requested.connect(paths.append)
    wait_for_ui(lambda: page.copy.isEnabled())
    assert page.tree.topLevelItemCount() == 2
    group = page.tree.topLevelItem(1)
    assert group.text(0) == 'b'
    assert [group.child(i).text(0) for i in range(2)] == ['Отчёт', 'Данные']
    page.tree.setCurrentItem(group.child(1))
    wait_for_ui(lambda: page.copy.isEnabled())
    assert page.markdown.toPlainText() == 'b'
    page.open_file.click()
    assert opened == [run / 'data_summary.md']
    page.tabs.button(1).click()
    assert page.models.rowCount() == 6
    assert page.models.item(0, 1).text() == 'Импорт'
    assert page.models.item(0, 4).text() == '—'
    assert page.models.item(1, 1).text() == 'Встроенная'
    assert page.models.horizontalHeaderItem(4).text() == 'F1 (val)'
    for row in range(1, 6):
        assert 0 < float(page.models.item(row, 4).text()) <= 1
        assert 'валидации' in page.models.item(row, 4).toolTip()
    page.test_button.click()
    page.folder.click()
    assert paths == [str(model)]
    assert opened[-1] == model.parent
    page.tabs.button(2).click()
    assert not page.open_file.isEnabled()
    page.tabs.button(0).click()
    wait_for_ui(lambda: page.copy.isEnabled())
    assert page.tree.currentItem().text(0) == 'Данные'
    assert page.markdown.toPlainText() == 'b'
    page.deleteLater()
    app.processEvents()


def test_changing_project_discards_old_preview(tmp_path, monkeypatch, wait_for_ui):
    app = QApplication.instance() or QApplication([])
    context = project(tmp_path)
    report = tmp_path / 'runs' / 'report.md'
    report.parent.mkdir()
    report.write_text('old')
    new = tmp_path / 'new'
    project(new)
    (new / 'runs').mkdir()
    (new / 'runs' / 'report.md').write_text('new')
    started = Event()
    resume = Event()

    def delayed(path):
        if path == report:
            started.set()
            resume.wait(5)
        return path.read_text()

    monkeypatch.setattr(artifacts, 'read_text_preview', delayed)
    page = artifacts.AdvancedArtifactsPage(context)
    page.refresh()
    try:
        wait_for_ui(started.is_set)
        assert context.set_project(new)
        page.refresh()
        wait_for_ui(lambda: page._current and page._current.path == new / 'runs' / 'report.md')
    finally:
        resume.set()
    wait_for_ui(lambda: page.copy.isEnabled())
    assert page.markdown.toPlainText() == 'new'
    page.deleteLater()
    app.processEvents()


def test_artifacts_to_testing_in_main_window(tmp_path, monkeypatch, wait_for_ui):
    import os

    from PySide6.QtCore import Qt

    import main_window
    from resources import apply_application_style

    app = QApplication.instance() or QApplication([])
    apply_application_style(app)
    context = project(tmp_path)
    run = tmp_path / 'runs' / 'ground_xyz'
    run.mkdir(parents=True)
    (run / 'best_model.pt').touch()
    (run / 'best.json').write_text(json.dumps({'target': 'ground', 'features': 'xyz', 'f1': 0.81}))
    (run / 'report.md').write_text('# Грунт\n\n- F1 0,81', encoding='utf-8')
    (run / 'data_summary.md').write_text('# Данные', encoding='utf-8')
    monkeypatch.setattr(main_window, 'StudioContext', lambda parent: context)
    window = main_window.MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(1280, 720)
    window.show()
    try:
        window.show_studio_section('artifacts')
        page = window.studio_pages['artifacts']
        wait_for_ui(page.copy.isEnabled)
        for theme in ('dark', 'light'):
            context.set_theme(theme)
            for i, name in enumerate(('documents', 'models')):
                page.tabs.button(i).click()
                if i == 0:
                    wait_for_ui(page.copy.isEnabled)
                app.processEvents()
                if folder := os.environ.get('MLSTUDIO_SCREENSHOTS'):
                    Path(folder).mkdir(parents=True, exist_ok=True)
                    assert window.grab().save(str(Path(folder) / f'{theme}-artifacts-{name}.png'))
        page.models.setCurrentCell(1, 0)
        expected = page.models.item(1, 6).text()
        page.test_button.click()
        testing = window.studio_pages['testing']
        assert window.stack.currentWidget() is testing
        wait_for_ui(lambda: testing.model_combo.currentData() == expected)
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_trial_metadata_uses_number_not_row_or_run_winner(tmp_path):
    run = tmp_path / 'runs' / 'manual'
    run.mkdir(parents=True)
    (run / 'best.json').write_text('{"target":"water","f1":0.95}')
    (run / 'trials.csv').write_text('number,f1,target,features\n4,0,ground,xyz\n1,0.42,,\n3,nan,,\n')
    for n in (1, 2, 3, 4):
        folder = run / f'trial_{n:04d}'
        folder.mkdir()
        (folder / 'best.pt').touch()
    (run / 'trial_0001' / 'config.json').write_text('{"target":"noise","features":"xyz_hag"}')
    (run / 'trial_0002' / 'metrics.json').write_text('{"best":{"f1":0.31}}')
    items = {e.path.parent.name: (e.target, e.features, e.f1) for e in scan_artifacts(tmp_path)}
    assert items == {
        'trial_0001': ('noise', 'xyz_hag', 0.42), 'trial_0002': ('', '', 0.31),
        'trial_0003': ('', '', None), 'trial_0004': ('ground', 'xyz', 0),
    }


def test_artifacts_reuse_project_snapshot_until_refresh(tmp_path, monkeypatch, wait_for_ui):
    import studio_index

    app = QApplication.instance() or QApplication([])
    context = project(tmp_path)
    scans = []
    original = studio_index.scan_artifacts

    def counted(root, **kwargs):
        scans.append(root)
        return original(root, **kwargs)

    monkeypatch.setattr(studio_index, 'scan_artifacts', counted)
    context.index.refresh()
    wait_for_ui(lambda: not context.index.busy)
    page = artifacts.AdvancedArtifactsPage(context)
    page.refresh()
    page.refresh()
    assert scans == [tmp_path.resolve()] and not context.index.busy
    report = tmp_path / 'runs' / 'report.md'
    report.parent.mkdir()
    report.write_text('New')
    page.refresh(force=True)
    wait_for_ui(lambda: page.copy.isEnabled())
    assert page.markdown.toPlainText() == 'New'
    assert len(scans) == 2
    report.unlink()
    context.index.invalidate()
    wait_for_ui(lambda: not context.index.busy)
    assert page.tree.topLevelItemCount() == 0
    page.deleteLater()
    app.processEvents()


def test_force_reload_replaces_document_with_same_size_and_mtime(tmp_path, wait_for_ui):
    import os

    app = QApplication.instance() or QApplication([])
    context = project(tmp_path)
    report = tmp_path / 'runs' / 'experiment' / 'report.md'
    report.parent.mkdir(parents=True)
    report.write_text('# Old')
    page = artifacts.AdvancedArtifactsPage(context)
    page.refresh()
    wait_for_ui(page.copy.isEnabled)
    assert page.markdown.toPlainText() == 'Old'
    old = report.stat()
    report.write_text('# New')
    os.utime(report, ns=(old.st_atime_ns, old.st_mtime_ns))
    page.refresh(force=True)
    wait_for_ui(lambda: not context.index.busy and not page._reader.busy)
    assert page.markdown.toPlainText() == 'New'
    page.deleteLater()
    app.processEvents()


def test_log_preview_shows_final_message_and_copies_full_file(tmp_path, monkeypatch, wait_for_ui):
    from types import SimpleNamespace

    app = QApplication.instance() or QApplication([])
    context = project(tmp_path)
    path = tmp_path / 'runs' / 'experiment' / 'train.log'
    path.parent.mkdir(parents=True)
    text = 'Начало\n' + 'метрики 0123456789\n' * 15000 + 'Готово'
    path.write_text(text, encoding='utf-8')
    page = artifacts.AdvancedArtifactsPage(context)
    page.refresh()
    page.tabs.button(2).click()
    wait_for_ui(page.copy.isEnabled)
    preview = page.plain.toPlainText()
    assert preview.startswith('Начало') and preview.endswith('Готово')
    assert 'скрыта' in preview and len(preview) < len(text)
    copied = []
    clipboard = SimpleNamespace(setText=copied.append)
    monkeypatch.setattr(artifacts, 'QApplication', SimpleNamespace(clipboard=lambda: clipboard))
    page.copy.click()
    wait_for_ui(page.copy.isEnabled)
    assert copied == [text]
    page.deleteLater()
    app.processEvents()
