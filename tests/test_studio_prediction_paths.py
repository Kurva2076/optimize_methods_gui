"""Повторный тест одной сцены не должен уничтожать предыдущие результаты."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

import predict_scene
from studio_dialogs import TestModelDialog as ModelDialog


@pytest.fixture
def form(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    project = tmp_path / 'Проект с пробелами'
    project.mkdir()
    (project / 'test.pt').touch()
    (project / 'scene.npy').touch()
    launches, messages = [], []

    def create(name, program, arguments, cwd):
        return SimpleNamespace(start=lambda: launches.append(([program, *arguments], cwd)))

    context = SimpleNamespace(
        project_root=project, python_executable=lambda: Path(sys.executable),
        processes=SimpleNamespace(create=create),
    )
    monkeypatch.setattr(QMessageBox, 'warning', lambda _, title, message: messages.append(message))
    dialog = ModelDialog(context, scene=Path('scene.npy'), checkpoint=Path('test.pt'))
    dialog.output.setText('результаты')
    yield dialog, project, launches, messages
    dialog.deleteLater()
    app.processEvents()


def test_stable_unique_tag_and_project_relative_paths(form):
    dialog, root, launches, messages = form
    automatic = dialog.tag.text()
    assert automatic and automatic == dialog.command()[-1]
    other = ModelDialog(dialog.context)
    assert other.command()[-1] != automatic
    other.deleteLater()
    dialog.tag.setText('Мой тест')
    assert dialog.command()[-1] == 'Мой тест'
    dialog.tag.clear()
    fresh = dialog.command()[-1]
    assert fresh and fresh != automatic
    assert fresh == dialog.tag.placeholderText()
    assert fresh in dialog.command_preview.toPlainText()
    command = dialog.command()
    assert command[2:] == [
        '--checkpoint', str(root / 'test.pt'), '--scene', str(root / 'scene.npy'),
        '--out-dir', str(root / 'результаты'), '--tag', fresh,
    ]
    dialog._start()
    assert launches == [(command, root)] and not messages
    assert (root / 'результаты').is_dir()


def test_reject_invalid_windows_tags_before_start(form):
    dialog, root, launches, messages = form
    for tag in ('../bad', r'..\bad', 'x:y', 'a*', '?', 'a"', '<', '>', '|', 'x.', 'NUL', 'com1.log', ' '):
        dialog.tag.setText(tag)
        dialog._start()
        assert 'тег' in messages.pop()
    assert not launches and not (root / 'результаты').exists()


@pytest.mark.parametrize('name', ['scenes__run.json', 'scene__run.npy'])
def test_existing_report_or_orphan_prediction_blocks_gui_and_cli(form, monkeypatch, name):
    dialog, root, launches, messages = form
    conflict = root / 'результаты' / name
    conflict.parent.mkdir()
    conflict.write_bytes(b'old')
    dialog.tag.setText('run')
    dialog._start()
    assert not launches and name in messages[-1]
    monkeypatch.setattr(sys, 'argv', dialog.command()[1:])
    monkeypatch.setattr(predict_scene, '_run', lambda *_: pytest.fail('Дошли до загрузки модели'))
    with pytest.raises(SystemExit) as exc:
        predict_scene.main()
    assert exc.value.code == 2
    assert list(conflict.parent.iterdir()) == [conflict] and conflict.read_bytes() == b'old'


def test_tag_reserved_for_whole_batch_even_for_disjoint_scenes(tmp_path):
    scenes = [tmp_path / 'a.npy', tmp_path / 'b.npy']
    with predict_scene._reserve_prediction(tmp_path, scenes, 'run') as report:
        assert report == tmp_path / 'scenes__run.json'
        with pytest.raises(FileExistsError):
            with predict_scene._reserve_prediction(tmp_path, [tmp_path / 'other.npy'], 'run'):
                pytest.fail('Два запуска получили один и тот же тег')
        assert report.with_suffix('.lock').exists()
    assert not report.with_suffix('.lock').exists()
    with pytest.raises(ValueError):
        with predict_scene._reserve_prediction(tmp_path, [*scenes, tmp_path / 'other' / 'A.npy'], 'run'):
            pytest.fail('Две сцены пишутся в один файл')
    assert not report.with_suffix('.lock').exists()
