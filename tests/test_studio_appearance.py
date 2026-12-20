"""Проверка общей темы на реальных виджетах Qt и снимки интерфейса для CI."""

import json
import os
import time
from pathlib import Path

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QPushButton

import main_window
from resources import apply_application_style
from studio_context import StudioContext


def test_studio_appearance(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    apply_application_style(app)
    context = StudioContext(
        settings=QSettings(str(tmp_path / 'test.ini'), QSettings.Format.IniFormat)
    )
    project = tmp_path / 'PointCloud' / 'workspace'
    project.mkdir(parents=True)
    (project / 'hpo_pointnet.py').touch()
    run = project / 'runs' / 'ground_xyz'
    run.mkdir(parents=True)
    metrics = {
        'iou': 0.82,
        'f1': 0.90,
        'precision': 0.92,
        'recall': 0.88,
        'confusion': [[12004, 25], [36, 8451]],
    }
    (run / 'best.json').write_text(
        json.dumps(
            {'target': 'ground', 'features': 'xyz', 'train': metrics, 'val': metrics}
        )
    )
    (run / 'trials.csv').write_text(
        'number,state,iou,f1,seconds\n1,COMPLETE,0.82,0.90,12\n'
    )
    assert context.set_project(project)
    process = context.processes.create('ground_xyz', 'python', ['train.py'], project)
    process.ingest_output(
        ''.join(
            f'trial=1 epoch={i} F1={0.65 + 0.004 * i:.4f} baseline=0.6000\n'
            for i in range(1, 51)
        )
    )
    monkeypatch.setattr(main_window, 'StudioContext', lambda parent: context)
    window = main_window.MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(1280, 720)
    window.show()
    output = os.environ.get('MLSTUDIO_SCREENSHOTS')

    def capture(widget, name):
        app.processEvents()
        if output:
            Path(output).mkdir(parents=True, exist_ok=True)
            assert widget.grab().save(str(Path(output) / f'{theme}-{name}.png'))

    try:
        for theme in ('dark', 'light'):
            context.set_theme(theme)
            for section in (
                'projects',
                'preprocessing',
                'runs',
                'live',
                'testing',
                'fusion',
                'scenarios',
                'artifacts',
                'environment',
            ):
                window.show_studio_section(section)
                page = window.studio_pages.get(section)
                if section == 'environment':
                    deadline = time.monotonic() + 5
                    while (
                        page._check_thread is not None and time.monotonic() < deadline
                    ):
                        app.processEvents()
                        time.sleep(0.01)
                    assert page._check_thread is None
                capture(window, section)
                if section == 'projects':
                    assert page.table.item(0, 0).text() == str(project)
                    actions = page.findChildren(QPushButton)
                    assert all(not button.icon().isNull() for button in actions)
                if section == 'live':
                    assert page.log.verticalScrollBar().isVisible()
                    assert not page.log.horizontalScrollBar().isVisible()
                    assert page.autoscroll.isChecked()
                    checked = page.autoscroll.grab().toImage()
                    page.autoscroll.click()
                    assert not page.autoscroll.isChecked()
                    assert checked != page.autoscroll.grab().toImage()
                    page.autoscroll.click()
                    assert page.restart_button.height() == page.stop_button.height()
                if section == 'runs':
                    for title in page.findChildren(QLabel, 'sectionLabel'):
                        color = title.palette().color(QPalette.ColorRole.WindowText)
                        assert (color.lightness() > 150) == (theme == 'dark')
                    for table in (
                        page.metrics_table,
                        page.train_confusion,
                        page.val_confusion,
                    ):
                        assert not table.horizontalScrollBar().isVisible(), (
                            table.width()
                        )
                        assert not table.verticalScrollBar().isVisible(), table.height()
                if section == 'fusion':
                    assert page.spins[0].isEnabled()
                    value = page.spins[0].value()
                    spin = page.spins[0]
                    QTest.mouseClick(
                        spin,
                        Qt.MouseButton.LeftButton,
                        pos=QPoint(spin.width() - 13, 9),
                    )
                    assert page.spins[0].value() > value
                    page.spins[0].setValue(value)
            box = QMessageBox(
                QMessageBox.Icon.Warning, 'Окружение', 'Подробности смотрите в Live.'
            )
            box.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            box.show()
            capture(box, 'message')
            message = box.findChild(QLabel, 'qt_msgbox_label')
            text = message.palette().color(QPalette.ColorRole.WindowText)
            assert (text.lightness() > 150) == (theme == 'dark')
            box.close()
    finally:
        window.close()
        app.processEvents()
