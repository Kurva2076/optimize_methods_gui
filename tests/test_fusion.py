import hashlib
import json
import sys
import time

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from fuse_scene import TARGETS, combine, find_runs, main
from screens.fusion import BUILTIN, FusionPage
from screens.studio import DatasetsPage
from screens.studio_advanced import AdvancedTestingPage
from studio_context import StudioContext
from studio_data import read_dataset


@pytest.fixture
def studio(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    root = tmp_path / "project"
    root.mkdir()
    (root / "hpo_pointnet.py").touch()
    context = StudioContext(settings=settings)
    context.set_project(root)
    folder = tmp_path / "Новые сцены"
    folder.mkdir()
    for i in range(1, 5):
        points = np.arange(9 * (20 + i), dtype="f").reshape(-1, 9)
        points[:, 0] = 2
        np.save(folder / f"{i:03}_cleaned.npy", points)
    context.link_dataset(folder)
    yield context, folder
    app.processEvents()


def test_arbitrary_dataset_names_and_rejected_files(studio):
    context, folder = studio
    (folder / "broken.npy").write_bytes(b"bad")
    np.save(folder / "prediction.npy", np.zeros(2))
    info = read_dataset(folder)
    assert len(info.rejected) == 2
    assert len(info.scenes) == 4
    assert not (folder / "hpo_pointnet.py").exists()
    assert StudioContext(settings=context.settings).datasets() == [info]
    context.link_dataset(folder, remove=True)
    assert not context.datasets()
    assert info.scenes[0].path.is_file()


def test_rapid_selection_keeps_last_scene(studio, wait_for_ui):
    context, folder = studio
    page = DatasetsPage(context)
    page.refresh()
    wait_for_ui(lambda: page.scene_model.rowCount() == 4)
    for row in (1, 0, 3, 1, 2):
        page.scene_table.setCurrentIndex(page.scene_model.index(row, 0))
    deadline = time.monotonic() + 6
    while page._preview_thread and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert page._preview_thread is None
    assert page.canvas.cloud.path == (folder / "003_cleaned.npy").resolve()
    page.deleteLater()


def test_result_relocation_missing_prediction_and_stale_cloud(studio, wait_for_ui):
    context, _folder = studio
    path = context.project_root / "tests"
    path.mkdir()
    scenes = []
    for i in range(1, 6):
        name = f"{i:03}_cleaned.npy"
        scenes.append({"path": "D:\\old\\exports\\" + name, "scene": name})
    scenes[3]["sha256"] = hashlib.sha256(b"other scene").hexdigest()
    report = {"model": {"target": "ground"}, "scenes": scenes}
    (path / "scenes__run.json").write_text(json.dumps(report))
    np.save(path / "001_cleaned__run.npy", np.ones(21))
    np.save(path / "003_cleaned__run.npy", np.ones(200))
    page = AdvancedTestingPage(context)
    wait_for_ui(lambda: page.canvas.cloud is not None)
    page.set_visual_mode("errors")
    assert page.canvas.cloud.source_count == 21
    page.scene_table.setCurrentIndex(page.scene_model.index(1, 0))
    wait_for_ui(lambda: not page._preview.busy)
    assert page.result_scene.currentIndex() == 1
    assert page.canvas.cloud.source_count == 22
    assert not page.mode_buttons["errors"].isEnabled()
    assert "Нет прогноза" in page.legend.text()
    page.result_scene.setCurrentIndex(2)
    wait_for_ui(lambda: not page._preview.busy)
    assert page.canvas.cloud.source_count == 23
    assert page._prediction is None
    for i in [3, 4]:
        page.result_scene.setCurrentIndex(i)
        wait_for_ui(lambda: not page._preview.busy)
        assert page.canvas.cloud is None
        assert page._cloud is None
        assert not page.mode_buttons["prediction"].isEnabled()
    page.result_scene.setCurrentIndex(0)
    wait_for_ui(lambda: not page._preview.busy)
    assert page.mode_buttons["prediction"].isEnabled()
    assert page.canvas.cloud.path.name == "001_cleaned.npy"
    page.deleteLater()


def test_priority_validation_and_identity():
    assert set(find_runs(BUILTIN)) == set(TARGETS)
    hits = np.array([[1, 0, 1, 1, 0], [0, 0, 1, 1, 0], [0] * 5, [1] * 5], bool)
    covered = np.array([True, True, True, False])
    scores = np.tile([0.1, 0, 0.3, 0.7, 0.8], (4, 1))
    order = ("building", "vegetation", "noise", "ground", "water")
    assert combine(hits, covered)[0].tolist() == [7, 3, 0, 255]
    assert combine(hits, covered, priority=order)[0].tolist() == [6, 6, 0, 255]
    assert combine(hits, covered, scores, True)[0].tolist() == [7, 6, 0, 255]
    assert combine(hits, covered, scores, priority=order)[0].tolist() == [6, 6, 0, 255]
    scores[:, 2] = 0.9
    assert combine(hits, covered, scores, True, priority=order)[0].tolist() == [
        3,
        3,
        0,
        255,
    ]
    with pytest.raises(ValueError):
        combine(hits, covered, priority=["noise"] * 5)


def test_gui_keeps_thresholds_per_class_and_scene(studio, wait_for_ui):
    context, _ = studio
    page = FusionPage(context)
    wait_for_ui(lambda: page.source.count() == 4)
    page.spins[0].setValue(0.345)
    page.move_priority(0, 1)
    page.save_settings()
    page.source.setCurrentIndex(1)
    assert page.thresholds()["noise"] == 0.24
    page.source.setCurrentIndex(0)
    assert page.priority[1] == "noise"
    assert page.thresholds()["noise"] == 0.345
    page.method.setCurrentIndex(page.method.findData("margin"))
    assert all(not button.isEnabled() for button, _, _ in page.arrows)
    page.reset_settings()
    assert tuple(page.priority) == TARGETS
    page.deleteLater()


def test_recombine_no_torch_and_compare(monkeypatch, tmp_path):
    xyz = np.arange(12, dtype="f").reshape(4, 3)
    source = tmp_path / "original.npy"
    np.save(source, np.column_stack(([2, 9, 5, 6], xyz)))
    cache = tmp_path / "probs.npz"
    np.savez(
        cache,
        source=str(source),
        xyz=xyz,
        targets=TARGETS,
        probabilities=np.array(
            [
                [0.6, 0, 0, 0, 0.9],
                [0, 0.8, 0, 0, 0],
                [0, 0, 0.8, 0.7, 0],
                [0, 0, 0, 0.9, 0],
            ]
        ),
        thresholds=np.full(5, 0.5),
    )
    result = tmp_path / "out" / "result.npz"
    priority = ["ground", "noise", "water", "building", "vegetation"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fuse_scene",
            "--from-probs",
            str(cache),
            "--out",
            str(result),
            "--priority",
            *priority,
            "--compare-reference",
            str(source),
            "--classified-scene",
            str(result.with_suffix(".npy")),
        ],
    )
    main()
    with np.load(result) as data:
        assert data["labels"].tolist() == [2, 9, 6, 6]
        assert list(data["priority"]) == priority
    for method in ("roofs", "margin", "hierarchy"):
        arr = np.load(result.parent / f"classified_{method}.npy")
        assert np.array_equal(arr[:, 1:], xyz)
        assert arr[:, 0].tolist() == [2, 9, 6 if method == "hierarchy" else 3, 6]
    assert "IoU" in (result.parent / "comparison.csv").read_text(encoding="utf-8-sig")
    np.save(source, np.column_stack(([2, 9, 5, 6], xyz[::-1])))
    with pytest.raises(ValueError, match="XYZ"):
        main()


def test_rescan_rechecks_prediction_without_json_change(studio, wait_for_ui):
    context, folder = studio
    path = context.project_root / "tests"
    path.mkdir()
    scene = folder / "001_cleaned.npy"
    report = {"model": {"target": "ground"}, "scenes": [{"scene": scene.name, "path": str(scene)}]}
    (path / "scenes__run.json").write_text(json.dumps(report))
    pred = path / "001_cleaned__run.npy"
    np.save(pred, np.ones(21))
    page = AdvancedTestingPage(context)
    wait_for_ui(lambda: page._prediction is not None)
    page.mode_buttons["prediction"].click()

    def refresh():
        page._rescan()
        assert page._prediction is None
        wait_for_ui(lambda: not context.index.busy and not page._preview.busy and not page._report.busy)

    np.save(pred, np.zeros(21))
    refresh()
    assert np.all(page._prediction == 0)
    pred.unlink()
    refresh()
    assert page._prediction is None and not page.mode_buttons["prediction"].isEnabled()
    assert "Нет прогноза" in page.legend.text()
    np.save(pred, np.ones(21))
    refresh()
    assert page.mode_buttons["prediction"].isEnabled() and np.all(page._prediction == 1)
    page.deleteLater()


def test_selection_survives_dataset_change_and_report_reordering(studio, wait_for_ui):
    context, folder = studio
    path = context.project_root / "tests"
    path.mkdir()
    scenes = [{"path": str(p), "scene": p.name} for p in sorted(folder.glob("*.npy"))]
    report = path / "scenes__run.json"
    report.write_text(json.dumps({"scenes": scenes}))
    page = AdvancedTestingPage(context)
    wait_for_ui(lambda: page.canvas.cloud is not None)
    page.result_scene.setCurrentIndex(1)
    wait_for_ui(lambda: not page._preview.busy)

    def refresh(row):
        page._rescan()
        wait_for_ui(lambda: not context.index.busy and not page._report.busy and not page._preview.busy)
        assert page.result_scene.currentIndex() == page.scene_table.currentIndex().row() == row
        assert page.canvas.cloud.path.name == scenes[row]["scene"]

    np.save(folder / "extra.npy", np.zeros((20, 9)))
    refresh(1)
    scenes.reverse()
    report.write_text(json.dumps({"scenes": scenes}, indent=2))
    refresh(2)
    scenes.pop(2)
    report.write_text(json.dumps({"scenes": scenes}))
    refresh(0)
    page.deleteLater()


def test_prediction_replacement_updates_full_resolution_scores(studio, wait_for_ui):
    context, folder = studio
    output = context.project_root / 'tests'
    output.mkdir()
    scene = folder / 'large.npy'
    points = 250_001
    data = np.zeros((points, 4), dtype=np.float32)
    data[:, 0] = 2
    data[:, 1] = np.arange(points)
    np.save(scene, data)
    report = {
        'model': {'target': 'ground'},
        'scenes': [
            {'scene': scene.name, 'path': str(scene), 'confusion': [[0, 0], [points, 0]], 'f1': 0},
            {'scene': 'other.npy', 'confusion': [[1, 0], [0, 3]], 'f1': 1},
        ],
    }
    source = output / 'scenes__run.json'
    source.write_text(json.dumps(report))
    pred = output / 'large__run.npy'
    np.save(pred, np.zeros(points, dtype=np.uint8))
    page = AdvancedTestingPage(context)
    wait_for_ui(lambda: page._prediction is not None)
    assert 'F1 0.0000' in page.metrics.text()
    np.save(pred, np.ones(points, dtype=np.uint8))
    page._rescan()
    wait_for_ui(lambda: page._prediction is not None)
    assert page.canvas.cloud.rendered_count == 250_000
    assert page.confusion.item(1, 1).text() == '250 001'
    assert page.scene_model.index(0, 2).data() == '1.0000'
    assert page.scene_model.index(0, 3).data() == 'NPY'
    assert page.scene_model.index(1, 3).data() == 'JSON'
    assert 'IoU 1.0000' in page.metrics.text()
    assert 'расходится с отчётом' in page.metrics.text()
    assert 'F1 0.0000' in page.overall_metrics.text()
    assert json.loads(source.read_text()) == report
    page.deleteLater()


def test_report_summary_stays_consistent_across_two_replaced_predictions(studio, wait_for_ui):
    context, folder = studio
    output = context.project_root / 'tests'
    output.mkdir()
    rows = []
    for i in [1, 2]:
        scene = folder / f'{i:03}_cleaned.npy'
        np.save(output / f'{scene.stem}__qa.npy', np.ones(20 + i, dtype=np.uint8))
        rows.append({'scene': scene.name, 'path': str(scene), 'f1': 0, 'confusion': [[0, 0], [20 + i, 0]]})
    report = {'model': {'target': 'ground'}, 'scenes': rows}
    (output / 'scenes__qa.json').write_text(json.dumps(report))
    page = AdvancedTestingPage(context)
    for action in (lambda: None, lambda: page.result_scene.setCurrentIndex(1), page._rescan):
        action()
        wait_for_ui(lambda: not context.index.busy and not page._preview.busy and page._prediction is not None)
        assert 'Модель отчёта (JSON)' in page.overall_metrics.text()
        assert 'Все сцены: IoU 0.0000 · F1 0.0000' in page.overall_metrics.text()
        assert 'расходится с отчётом' in page.metrics.text()
        assert 'Пересчёт по NPY' in page.metrics.text()
        assert 'F1 1.0000' in page.metrics.text()
        row = page.result_scene.currentIndex()
        assert page.scene_model.index(row, 2).data() == '1.0000'
        assert page.scene_model.index(row, 3).data() == 'NPY'
        assert page.current_result == report
    page.deleteLater()


def test_external_report_identifies_model_independently_of_launch_selection(studio, wait_for_ui):
    context, folder = studio
    external = folder.parent / 'Прогоны вне проекта'
    run = external / 'roof'
    output = run / 'pred'
    output.mkdir(parents=True)
    checkpoint = run / 'best_model.pt'
    checkpoint.touch()
    (run / 'best.json').write_text('{}')
    scene = folder / '001_cleaned.npy'
    report = output / 'scenes__qa.json'
    report.write_text(json.dumps({
        'model': {'target': 'building', 'checkpoint': str(checkpoint)},
        'scenes': [{'path': str(scene), 'scene': scene.name}],
    }))
    context.link_runs(external)
    page = AdvancedTestingPage(context)
    wait_for_ui(lambda: page.canvas.cloud is not None)
    assert page.result_list.currentItem().toolTip() == str(report)
    assert page.model_combo.findData(str(checkpoint)) >= 0
    page.model_combo.setCurrentIndex(page.model_combo.count() - 1)
    assert page.overall_metrics.toolTip() == str(checkpoint)
    assert 'roof' in page.overall_metrics.text()
    assert 'Здания' in page.overall_metrics.text()
    page.deleteLater()


def test_incomplete_report_keeps_scene_interactive(studio, wait_for_ui):
    context, folder = studio
    output = context.project_root / 'tests'
    output.mkdir()
    scene = folder / '001_cleaned.npy'
    report = {'model': {'target': 'ground'},
              'scenes': [{'path': str(scene), 'scene': scene.name, 'f1': None, 'iou': None}]}
    (output / 'scenes__partial.json').write_text(json.dumps(report))
    page = AdvancedTestingPage(context)
    wait_for_ui(lambda: page.canvas.cloud is not None)
    assert 'Чтение' not in page.overall_metrics.text()
    assert 'F1 —' in page.metrics.text()
    assert page.scene_model.index(0, 2).data() == '—'
    assert 'Нет прогноза' in page.legend.text()
    np.save(output / '001_cleaned__partial.npy', np.ones(21, dtype=np.uint8))
    page._rescan()
    wait_for_ui(lambda: page._prediction is not None)
    assert 'F1 1.0000' in page.metrics.text()
    assert page.scene_model.index(0, 2).data() == '1.0000'
    assert page.scene_model.index(0, 3).data() == 'NPY'
    assert 'F1 —' in page.overall_metrics.text()
    assert page.current_result == report
    page.deleteLater()


def test_visual_mode_and_unrelated_changes_preserve_camera(studio, wait_for_ui):
    context, folder = studio
    output = context.project_root / 'tests'
    output.mkdir()
    scene = folder / '001_cleaned.npy'
    report = {'model': {'target': 'ground'}, 'scenes': [{'scene': scene.name, 'path': str(scene)}]}
    (output / 'scenes__run.json').write_text(json.dumps(report))
    np.save(output / '001_cleaned__run.npy', np.ones(21))
    page = AdvancedTestingPage(context)
    wait_for_ui(lambda: page._prediction is not None)
    canvas = page.canvas
    canvas.set_view('top')
    canvas.distance /= 4
    canvas.target[:] = [2, 4, 8]

    def pose():
        return canvas.yaw, canvas.pitch, canvas.distance, tuple(canvas.target)

    start = pose()
    for mode in ('prediction', 'errors', 'classes'):
        page.mode_buttons[mode].click()
        assert pose() == start
    cloud = page._cloud
    np.save(folder / 'extra.npy', np.zeros((20, 9)))
    context.index.refresh(force=True)
    wait_for_ui(lambda: not context.index.busy and not page._preview.busy)
    assert page._cloud is cloud
    assert pose() == start
    page._rescan()
    wait_for_ui(lambda: page._prediction is not None)
    assert pose() == start
    page.deleteLater()
