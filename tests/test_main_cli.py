from pathlib import Path

from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QLabel

from main import apply_initial_directories, parse_application_arguments
from main_window import MainWindow
from resources import apply_application_style
from screens.preprocessing import PreprocessingScreen
from studio_theme import apply_studio_theme


def test_parse_application_arguments_accepts_initial_directories(
    tmp_path: Path,
) -> None:
    input_directory = tmp_path / 'input'
    output_directory = tmp_path / 'output'
    input_directory.mkdir()
    output_directory.mkdir()

    arguments, qt_arguments = parse_application_arguments(
        [
            '--input-dir',
            str(input_directory),
            '--output-dir',
            str(output_directory),
            '-style',
            'fusion',
        ]
    )

    assert arguments.input_dir == input_directory.resolve()
    assert arguments.output_dir == output_directory.resolve()
    assert qt_arguments == ['-style', 'fusion']


def test_parse_application_arguments_accepts_packaged_smoke_test() -> None:
    arguments, qt_arguments = parse_application_arguments(['--smoke-test'])

    assert arguments.smoke_test is True
    assert qt_arguments == []


def test_apply_initial_directories_fills_preprocessing_screen(
    tmp_path: Path, wait_for_ui,
) -> None:
    app = QApplication.instance() or QApplication([])
    input_directory = tmp_path / 'input'
    output_directory = tmp_path / 'output'
    input_directory.mkdir()
    output_directory.mkdir()
    (input_directory / 'cloud.xyz').write_text('0 0 0 0\n', encoding='utf-8')

    window = MainWindow()
    apply_initial_directories(window, input_directory, output_directory)
    preprocessing = next(
        screen
        for screen in window.screens
        if isinstance(screen, PreprocessingScreen)
    )

    wait_for_ui(lambda: not preprocessing._preparing)
    assert preprocessing.input_dir == str(input_directory)
    assert preprocessing.output_dir == str(output_directory)
    assert [path.name for path in preprocessing.all_files] == ['cloud.xyz']
    assert preprocessing.files_count_label.text() == 'Выбранные файлы (1)'
    assert preprocessing.output_label.text() == str(output_directory)

    window.deleteLater()
    app.processEvents()


def test_preprocessing_drop_zone_text_follows_theme() -> None:
    app = QApplication.instance() or QApplication([])
    apply_application_style(app)
    apply_studio_theme('light', app)
    screen = PreprocessingScreen()
    screen.show()
    app.processEvents()

    primary = screen.findChild(QLabel, 'dropZonePrimary')
    secondary = screen.findChild(QLabel, 'dropZoneSecondary')
    assert primary is not None
    assert secondary is not None
    assert primary.palette().color(QPalette.ColorRole.WindowText).name() == '#171717'
    assert secondary.palette().color(QPalette.ColorRole.WindowText).name() == '#737b89'

    apply_studio_theme('dark', app)
    app.processEvents()
    assert primary.palette().color(QPalette.ColorRole.WindowText).name() == '#e6edf7'
    assert secondary.palette().color(QPalette.ColorRole.WindowText).name() == '#9baac0'

    screen.close()
    screen.deleteLater()
    apply_studio_theme('light', app)
    app.processEvents()
