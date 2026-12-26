import os
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from studio_processes import ManagedProcess


def test_packaged_scripts_are_separate_from_gui_extensions():
    build = Path('build_windows.ps1').read_text(encoding='utf-8')
    for script in ('predict_scene', 'fuse_scene', 'compare_scene', 'fusion_inference', 'hpo_pointnet'):
        assert f"'{script}.py;ml_runtime'" in build
        assert f"'{script}.py;.'" not in build
    assert "'hpo_core;ml_runtime/hpo_core'" in build


def test_child_does_not_inherit_gui_python_or_qt_paths(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    bundle = tmp_path / '_MEI123'
    other = tmp_path / '_MEI123-other'
    monkeypatch.setattr(sys, '_MEIPASS', str(bundle), raising=False)
    monkeypatch.setenv('PYTHONHOME', str(bundle))
    monkeypatch.setenv('PYTHONPATH', str(bundle))
    monkeypatch.setenv('PATH', os.pathsep.join(map(str, (bundle, bundle / 'PySide6', other))))
    job = ManagedProcess('training', sys.executable, [], tmp_path)
    environment = job.process.processEnvironment()
    assert environment.value('PATH') == str(other)
    assert not environment.contains('PYTHONHOME')
    assert not environment.contains('PYTHONPATH')
    assert environment.value('PYTHONIOENCODING') == 'utf-8'
    assert os.environ['PYTHONHOME'] == str(bundle)
    app.processEvents()


def test_windows_restores_gui_dll_directory_even_on_failed_start(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    import pytest
    import studio_processes

    calls = []

    class Kernel:
        def GetDllDirectoryW(self, size, buffer):
            buffer.value = r'C:\Temp\_MEI123'
            return len(buffer.value)

        def SetDllDirectoryW(self, directory):
            calls.append(directory)
            return True

    monkeypatch.setattr(studio_processes, 'sys', SimpleNamespace(platform='win32', _MEIPASS='bundle'))
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *args, **kwargs: Kernel(), raising=False)
    with pytest.raises(OSError, match='start failed'):
        with studio_processes._external_dll_search():
            assert calls == [None]
            raise OSError('start failed')
    assert calls == [None, r'C:\Temp\_MEI123']
