import json
import os
import sys
from pathlib import Path

import pytest
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QLabel, QScrollArea

import studio_dialogs
import studio_environment
from resources import apply_application_style
from studio_dialogs import (
    FIXED_PARAM_DEFAULTS,
    LaunchDialog,
    launch_compatibility_differences,
    parse_extra_arguments,
    validate_fixed_params,
    write_json_exclusive,
)
from studio_environment import inspect_environment
from studio_processes import ProcessRegistry
from studio_theme import apply_studio_theme


class FakeContext:
    def __init__(self, root: Path) -> None:
        self.project_root = root
        self.processes = ProcessRegistry()

    def link_runs(self, path):
        self.linked_directory = path

    @staticmethod
    def python_executable() -> Path:
        return Path(sys.executable)


def project(tmp_path: Path) -> Path:
    (tmp_path / 'hpo_pointnet.py').write_text('', encoding='utf-8')
    (tmp_path / 'run_all.py').write_text('', encoding='utf-8')
    (tmp_path / 'exports').mkdir()
    (tmp_path / 'exports_final').mkdir()
    return tmp_path


def test_single_launch_command_uses_real_hpo_arguments(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    root = project(tmp_path)
    dialog = LaunchDialog(FakeContext(root), root / 'exports')
    dialog.runs_dir.setText(str(root / 'custom-runs'))
    dialog.run_name.setText('vegetation_xyz_hag')
    dialog.target.setCurrentText('vegetation')
    dialog.features.setCurrentText('xyz_hag')
    dialog.extra_args.setText('--boundary-space xy')
    dialog.manual_params.setChecked(True)

    command = dialog.command()

    assert command[1] == str(root / 'hpo_pointnet.py')
    assert command[command.index('--data-dir') + 1] == str(root / 'exports')
    assert command[command.index('--output-dir') + 1] == str(
        root / 'custom-runs' / 'vegetation_xyz_hag'
    )
    assert command[command.index('--target') + 1] == 'vegetation'
    assert command[command.index('--features') + 1] == 'xyz_hag'
    assert '--equibatch' in command
    assert command[command.index('--equibatch-positive-fraction') + 1] == '0.5'
    assert command[-2:] == ['--boundary-space', 'xy']
    assert '--fixed-params' in command
    dialog.deleteLater()
    app.processEvents()


def test_scenario_command_uses_run_all_and_final_dataset(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    root = project(tmp_path)
    dialog = LaunchDialog(FakeContext(root), root / 'exports')
    dialog.mode.setCurrentIndex(1)
    dialog.tasks.setText('2 3 final 7')
    dialog.runs_dir.setText(str(root / 'runs-other'))
    dialog.final_dataset.setText(str(root / 'exports_final'))

    command = dialog.command()

    assert command[1] == str(root / 'run_all.py')
    tasks = command[command.index('--tasks') + 1 : command.index('--data')]
    assert tasks == ['2', '3', 'final', '7']
    assert command[command.index('--final-data') + 1] == str(root / 'exports_final')
    assert command[command.index('--runs') + 1] == str(root / 'runs-other')
    dialog.deleteLater()
    app.processEvents()


def test_launch_dialog_form_follows_light_and_dark_themes(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    apply_application_style(app)
    root = project(tmp_path)
    apply_studio_theme('light', app)
    dialog = LaunchDialog(FakeContext(root), root / 'exports')
    dialog.show()
    app.processEvents()

    scroll = dialog.findChild(QScrollArea, 'launchFormScroll')
    dialog.manual_params.setChecked(True)
    dialog.fixed_params.strategy.setCurrentIndex(1)
    app.processEvents()

    def check_editor(theme):
        app.processEvents()
        scroll.ensureWidgetVisible(dialog.fixed_params, 0, 10)
        field = dialog.fixed_params.fields['lr']
        assert field.isVisible()
        assert not scroll.horizontalScrollBar().isVisible()
        assert (field.palette().color(QPalette.ColorRole.Text).lightness() > 150) == (theme == 'dark')
        if folder := os.environ.get('MLSTUDIO_SCREENSHOTS'):
            Path(folder).mkdir(parents=True, exist_ok=True)
            assert dialog.grab().save(str(Path(folder) / f'{theme}-hyperparameters.png'))

    check_editor('light')
    label = dialog.findChild(QLabel, 'launchFormLabel')
    assert scroll is not None
    assert label is not None
    assert label.palette().color(QPalette.ColorRole.WindowText).name() == '#344054'
    assert scroll.viewport().palette().color(QPalette.ColorRole.Window).name() == '#f3f7fc'

    apply_studio_theme('dark', app)
    app.processEvents()
    check_editor('dark')
    assert label.palette().color(QPalette.ColorRole.WindowText).name() == '#d8e2f0'
    assert scroll.viewport().palette().color(QPalette.ColorRole.Window).name() == '#0b1220'

    dialog.close()
    dialog.deleteLater()
    apply_studio_theme('light', app)
    app.processEvents()


def test_extra_arguments_are_parsed_without_shell() -> None:
    assert parse_extra_arguments('--name "two words" --flag') == [
        '--name',
        'two words',
        '--flag',
    ]
    with pytest.raises(ValueError):
        parse_extra_arguments('--name "not closed')


def test_extra_arguments_keep_windows_backslashes(monkeypatch) -> None:
    with monkeypatch.context() as scoped:
        scoped.setattr(studio_dialogs.os, 'name', 'nt')
        assert parse_extra_arguments(r'--data C:\LiDAR\exports --flag') == [
            '--data',
            r'C:\LiDAR\exports',
            '--flag',
        ]


def test_fixed_params_validate_ranges_and_never_overwrite(tmp_path: Path) -> None:
    valid = validate_fixed_params(FIXED_PARAM_DEFAULTS)
    path = tmp_path / 'params.json'
    write_json_exclusive(path, valid)
    write_json_exclusive(path, valid)
    changed = dict(valid, lr=0.002)
    with pytest.raises(FileExistsError):
        write_json_exclusive(path, changed)
    with pytest.raises(ValueError, match='dropout'):
        validate_fixed_params(dict(valid, dropout=0.8))


def test_continuation_reports_exact_incompatible_field(tmp_path: Path) -> None:
    output = tmp_path / 'runs' / 'ground_xyz'
    output.mkdir(parents=True)
    (output / 'study.db').touch()
    expected = {
        'data_dir': str(tmp_path / 'exports'),
        'seed': 42,
        'epochs': 10,
    }
    (output / 'split.json').write_text(
        json.dumps(dict(expected, epochs=8)),
        encoding='utf-8',
    )

    differences = launch_compatibility_differences(output, expected)

    assert differences == ['epochs: было 8, запрошено 10']


def test_environment_check_is_explicit_when_venv_missing(tmp_path: Path) -> None:
    status = inspect_environment(tmp_path)
    assert status.ready is False
    assert status.error == '.venv311 не найдена'


def test_windows_environment_check_never_opens_console(tmp_path: Path, monkeypatch) -> None:
    python = tmp_path / '.venv311' / 'Scripts' / 'python.exe'
    python.parent.mkdir(parents=True)
    python.touch()
    captured: dict[str, object] = {}

    class Result:
        returncode = 0
        stdout = json.dumps(
            {
                'python': '3.11.9',
                'numpy': '2.0',
                'torch': '2.8',
                'optuna': '4.0',
                'torch_pointcloud': '0.0.16',
                'scipy': 'installed',
                'pyg_lib': 'installed',
                'torch_geometric': 'installed',
                'cuda': True,
            }
        )
        stderr = ''

    def fake_run(*_args, **kwargs):
        captured.update(kwargs)
        return Result()

    monkeypatch.setattr(studio_environment, 'environment_python', lambda _root: python)
    monkeypatch.setattr(
        studio_environment,
        'hidden_process_creation_flags',
        lambda: 0x08000000,
    )
    monkeypatch.setattr(studio_environment.subprocess, 'run', fake_run)

    status = inspect_environment(tmp_path)

    assert status.ready is True
    assert captured['creationflags'] == 0x08000000

    packages = json.loads(Result.stdout)
    del packages['pyg_lib']
    Result.stdout = json.dumps(packages)
    incomplete = inspect_environment(tmp_path)
    assert not incomplete.ready and 'pyg_lib' in incomplete.error


def test_windows_build_is_one_file() -> None:
    build = Path('build_windows.ps1').read_text(encoding='utf-8')
    assert '--onefile' in build
    assert '--onedir' not in build
    assert '--windowed' in build


def test_manual_form_numeric_input_and_strategy(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    dialog = LaunchDialog(FakeContext(project(tmp_path)))
    dialog.show()
    editor = dialog.fixed_params
    assert not editor.isVisible()
    dialog.manual_params.click()
    app.processEvents()
    assert editor.isVisible() and not dialog.trials.isVisible()
    assert editor.parameters() == FIXED_PARAM_DEFAULTS
    editor.fields['lr'].setText('0,0001')
    editor.fields['weight_decay'].setText('0.00001')
    editor.fields['radius_l0'].setText('0,5')
    editor.fields['dropout'].setText('0')
    editor.fields['n_points_l0'].setValue(4096)
    editor.fields['nsample'].setValue(16)
    editor.fields['batch_size'].group.button(2).click()
    editor.fields['n_sa_layers'].group.button(0).click()
    editor.fields['use_MSG'].group.button(1).click()
    expected = {
        'lr': 0.0001, 'weight_decay': 0.00001, 'radius_l0': 0.5,
        'dropout': 0.0, 'n_points_l0': 4096, 'nsample': 16,
        'batch_size': 4, 'n_sa_layers': 2, 'use_MSG': True,
    }
    assert editor.parameters() == expected
    assert dialog._validate() is None
    assert dialog.command()[dialog.command().index('--n-trials') + 1] == '1'
    editor.strategy.setCurrentIndex(1)
    editor.trials.setValue(8)
    assert dialog.command()[dialog.command().index('--n-trials') + 1] == '8'
    assert dialog.command_preview.toPlainText() == dialog.display_command()
    dialog.manual_params.click()
    assert '--fixed-params' not in dialog.command()
    assert dialog.trials.isVisible() and not editor.isVisible()
    dialog.manual_params.click()
    assert editor.parameters() == expected
    editor.fields['lr'].setText('0,000001')
    assert 'Скорость обучения' in dialog._validate()
    editor.fields['lr'].setText('nan')
    assert 'Скорость обучения' in dialog._validate()
    dialog.mode.setCurrentIndex(1)
    assert not editor.isVisible() and dialog.trials.isVisible()
    assert '--fixed-params' not in dialog.command()
    assert dialog._validate() is None
    dialog.close()
    dialog.deleteLater()
    app.processEvents()


def test_manual_autofill_uses_matching_complete_params_and_keeps_precision(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    root = project(tmp_path)
    dialog = LaunchDialog(FakeContext(root))
    dialog.manual_params.setChecked(True)
    editor = dialog.fixed_params
    editor.autofill.click()
    assert editor.parameters() == FIXED_PARAM_DEFAULTS
    assert 'Нет подходящих' in editor.source.text()
    params = dict(FIXED_PARAM_DEFAULTS, weight_decay=5.319658531664029e-05)
    base = {'target': 'ground', 'features': 'xyz', 'f1': 0.99, 'params': params}
    for name, result in {
        'best_valid': dict(base, f1=0.8),
        'lower_f1': dict(base, f1=0.6, params=FIXED_PARAM_DEFAULTS),
        'wrong_class': dict(base, target='building'),
        'wrong_features': dict(base, features='xyz_hag'),
        'wrong_search': dict(base, search_space=5),
        'missing_keys': dict(base, params={'lr': 0.001}),
        'invalid': dict(base, params=dict(params, use_MSG=1)),
    }.items():
        run = root / 'runs' / name
        run.mkdir(parents=True)
        (run / 'best.json').write_text(json.dumps(result), encoding='utf-8')
    editor.autofill.click()
    assert 'best_valid' in editor.source.text()
    assert editor.parameters() == params
    dialog.deleteLater()
    app.processEvents()


def test_restore_run_and_reject_manual_inside_existing_study(tmp_path, monkeypatch):
    from studio_data import RunInfo

    app = QApplication.instance() or QApplication([])
    root = project(tmp_path)
    dialog = LaunchDialog(FakeContext(root))
    output = root / 'runs' / 'water_result'
    output.mkdir(parents=True)
    (output / 'study.db').write_bytes(b'preserve')
    data = {
        'params': dict(FIXED_PARAM_DEFAULTS, nsample=18),
        'epochs': 15, 'seed': 7, 'data_dir': 'exports',
        'positive_fraction': 0.3, 'class_weight_power': 0.55,
        'loss': '(1-0.7)*focal(gamma=2)+0.7*lovasz',
        'boundary_weight': 1.5, 'boundary_space': 'xy',
    }
    run = RunInfo(output, output.name, 'water', 'xyz_hag', best=data)
    dialog.restore_run(run)
    assert dialog.output_directory() == output
    assert dialog.loss.currentText() == 'focal_lovasz'
    assert dialog.lovasz_weight.value() == 0.7
    assert dialog.fixed_params.parameters() == data['params']
    (output / 'split.json').write_text(
        json.dumps(dict(dialog._expected_compatibility(), data_dir='exports')), encoding='utf-8'
    )
    assert dialog._validate() is None
    dialog.manual_params.click()
    assert 'нового исследования' in dialog._validate()
    monkeypatch.setattr(
        studio_dialogs.QMessageBox, 'question',
        lambda *args: studio_dialogs.QMessageBox.StandardButton.Yes,
    )
    dialog._start()
    assert dialog.run_name.text() == 'water_xyz_hag_custom'
    assert (output / 'study.db').read_bytes() == b'preserve'
    assert dialog._validate() is None
    assert not dialog.fixed_params_path().exists()
    dialog.deleteLater()
    app.processEvents()


def test_manual_launch_writes_json_and_restores_live_command(tmp_path, monkeypatch):
    from studio_processes import ManagedProcess

    app = QApplication.instance() or QApplication([])
    root = project(tmp_path)
    context = FakeContext(root)
    dialog = LaunchDialog(context)
    dialog.runs_dir.setText('мои прогоны')
    dialog.manual_params.click()
    dialog.fixed_params.strategy.setCurrentIndex(1)
    dialog.fixed_params.trials.setValue(8)
    dialog.fixed_params.fields['lr'].setText('0,00035')
    dialog.extra_args.setText('--boundary-weight 1.2 --boundary-space xy')
    command = dialog.command()
    started = []
    monkeypatch.setattr(ManagedProcess, 'start', lambda process: started.append(process))
    dialog._start()
    assert len(started) == 1
    assert context.linked_directory == root / 'мои прогоны'
    assert list(started[0].command) == command
    path = Path(command[command.index('--fixed-params') + 1])
    assert path.parent == root / 'мои прогоны' / '.gui_configs'
    assert json.loads(path.read_text(encoding='utf-8')) == dialog.fixed_params.parameters()
    restored = LaunchDialog(context)
    restored.restore_command(command)
    assert restored.command() == command
    assert restored.fixed_params.parameters() == dialog.fixed_params.parameters()
    dialog.deleteLater()
    restored.deleteLater()
    app.processEvents()


def test_legacy_weight_decay_must_be_corrected_without_losing_other_fields(tmp_path):
    from studio_data import RunInfo

    app = QApplication.instance() or QApplication([])
    root = project(tmp_path)
    output = root / 'runs' / 'vegetation_xyz_hag_custom'
    output.mkdir(parents=True)
    params = dict(lr=0.00124, weight_decay=3.6e-6, dropout=0.485, batch_size=3,
                  n_sa_layers=3, n_points_l0=3856, radius_l0=0.09, nsample=25, use_MSG=True)
    data = dict(target='vegetation', features='xyz_hag', params=params, f1=0.98366)
    (output / 'best.json').write_text(json.dumps(data))
    for autofill in (False, True):
        dialog = LaunchDialog(FakeContext(root))
        dialog.manual_params.click()
        if autofill:
            dialog.target.setCurrentText('vegetation')
            dialog.features.setCurrentText('xyz_hag')
            dialog.fixed_params.autofill.click()
        else:
            dialog.restore_run(RunInfo(output, output.name, 'vegetation', 'xyz_hag', best=data))
        dialog.run_name.setText('new_run')
        field = dialog.fixed_params.fields['weight_decay']
        assert field.text() == '0,0000036'
        assert 'weight_decay' in dialog.fixed_params.source.text()
        assert 'weight_decay' in dialog._validate()
        field.setText('0,00001')
        field.textEdited.emit(field.text())
        assert 'weight_decay' not in dialog.fixed_params.source.text()
        assert dialog._validate() is None
        assert dialog.fixed_params.parameters() == dict(params, weight_decay=1e-5)
        dialog.deleteLater()
    app.processEvents()


def test_live_restore_and_compatibility_accept_equals_and_repeated_cli_flags(tmp_path):
    app = QApplication.instance() or QApplication([])
    context = FakeContext(project(tmp_path))
    dialog = LaunchDialog(context)
    dialog.extra_args.setText(
        '--boundary-weight 1.2 --boundary-weight=2 --boundary-space=xy '
        '--boundary-patch-fraction=0.2 --boundary-radius=0.7'
    )
    restored = LaunchDialog(context)
    restored.restore_command(dialog.command())
    assert restored.command() == dialog.command()
    expected = restored._expected_compatibility()
    assert expected['boundary_weight'] == 2
    assert expected['boundary_space'] == 'xy'
    assert expected['boundary_fraction'] == 0.2
    assert expected['boundary_radius'] == 0.7
    restored.extra_args.setText('--boundary-weight=')
    assert 'нужно значение' in restored._validate()
    dialog.deleteLater()
    restored.deleteLater()
    app.processEvents()
