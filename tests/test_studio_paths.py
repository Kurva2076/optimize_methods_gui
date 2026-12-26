"""Регрессии выбора пользовательского каталога прогонов в ML Studio."""

import json
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from screens.studio_advanced import AdvancedRunsPage
from studio_context import StudioContext
from studio_dialogs import LaunchDialog
from studio_widgets import StudioSidebar


def test_custom_runs_survive_restart_and_stay_scoped_to_project(tmp_path: Path, wait_for_ui):
    app = QApplication.instance() or QApplication([])
    settings = tmp_path / 'paths.ini'

    def reopen():
        return StudioContext(settings=QSettings(str(settings), QSettings.Format.IniFormat))

    project = tmp_path / 'проект'
    other = tmp_path / 'другой'
    for folder in (project, other):
        folder.mkdir()
        (folder / 'hpo_pointnet.py').touch()
    context = reopen()
    assert context.set_project(project)
    custom = tmp_path / 'внешние прогоны'
    default = project / 'runs'
    for folder in (default, custom):
        run = folder / 'ground_xyz'
        (run / 'pred').mkdir(parents=True)
        (run / 'best.json').write_text(json.dumps({'params': {'dropout': 0.2}}))
        (run / 'best_model.pt').touch()
        (run / 'report.md').touch()
        (run / 'pred' / 'scenes__test.json').write_text('[]')
        context.link_runs(folder)
    (custom / 'unrelated').mkdir()
    (custom / 'unrelated' / 'private.md').touch()
    context.link_runs(custom)
    context.settings.sync()
    context = reopen()
    assert context.run_directories == (default, custom)
    context.index.refresh()
    wait_for_ui(lambda: not context.index.busy)
    snapshot = context.index.snapshot
    assert {m.path.parent.parent for m in snapshot.models} == {default, custom}
    docs = [a for a in snapshot.artifacts if a.category == 'Документы']
    assert len(docs) == len({a.run_name for a in docs}) == 2
    assert {p.parents[2] for p, _ in snapshot.reports} == {default, custom}
    sidebar = StudioSidebar(context)
    assert sidebar.buttons['runs'].text() == 'Запуски · 2'
    page = AdvancedRunsPage(context)
    page.refresh()
    assert len(page.runs) == 2
    page.run_list.clearSelection()
    page.run_list.setCurrentRow(1)
    page.refresh()
    assert page.current_run().path == custom / 'ground_xyz'
    assert page.export_params() == custom / 'ground_xyz.params.json'
    dialog = LaunchDialog(context)
    dialog.restore_run(page.current_run())
    assert dialog.output_directory() == custom / 'ground_xyz'
    assert context.set_project(other)
    wait_for_ui(lambda: not context.index.busy)
    assert context.run_directories == (other / 'runs',)
    assert not context.index.snapshot.models
    assert not context.index.snapshot.reports
    for widget in (sidebar, page, dialog):
        widget.deleteLater()
    app.processEvents()


def test_uncovered_points_are_excluded_from_both_rows_of_confusion():
    import numpy as np
    from predict_scene import scene_metrics

    labels = np.array([[2], [6], [2], [6]])
    partial = scene_metrics(np.array([1, 0, 255, 255]), labels, 'ground')
    assert partial['confusion'] == [[1, 0], [0, 1]]
    assert partial['not_covered'] == 2
    empty = scene_metrics(np.full(4, 255), labels, 'ground')
    assert empty['confusion'] == [[0, 0], [0, 0]]
    assert empty['not_covered'] == empty['points'] == 4


def test_displayed_fusion_method_survives_change_until_rerun(tmp_path, wait_for_ui):
    import numpy as np
    from screens.fusion import FusionPage, NAMES

    app = QApplication.instance() or QApplication([])
    context = StudioContext(settings=QSettings(str(tmp_path / 'fusion.ini'), QSettings.Format.IniFormat))
    (tmp_path / 'hpo_pointnet.py').touch()
    context.set_project(tmp_path)
    page = FusionPage(context)
    wait_for_ui(lambda: not context.index.busy)
    output = tmp_path / 'result'
    output.mkdir()
    (output / 'result.json').write_text(json.dumps({'points': 2, 'conflicts': 0, 'counts': {'255': 0}}))
    np.save(output / 'classified.npy', np.array([[2, 1, 2, 3], [6, 2, 3, 4]]))
    page.method.setCurrentIndex(page.method.findData('margin'))
    page.finished(0, output, 'margin')
    wait_for_ui(lambda: not page._preview.busy)
    page.method.setCurrentIndex(page.method.findData('hierarchy'))
    assert page.result_title.text() == NAMES['margin']
    assert page.open_3d.isEnabled()
    page.clear_output()
    assert page.result_title.text() == 'Результат'
    assert not page.open_3d.isEnabled()
    page.deleteLater()
    app.processEvents()
