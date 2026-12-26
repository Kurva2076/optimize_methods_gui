import argparse
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from main_window import MainWindow
from qt_runtime import prepare_qt_runtime
from resources import apply_application_style
from resources import load_styles as load_application_styles
from screens.preprocessing import PreprocessingScreen


def load_styles() -> str:
    """Обратная совместимость для скриптов, импортировавших загрузчик из main."""
    return load_application_styles()


def existing_directory(value: str) -> Path:
    directory = Path(value).expanduser().resolve()
    if not directory.is_dir():
        raise argparse.ArgumentTypeError(f'Папка не найдена: {directory}')
    return directory


def parse_application_arguments(
    arguments: list[str] | None = None,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description='PointCloud — классификация облаков точек',
    )
    parser.add_argument(
        '--input-dir',
        type=existing_directory,
        help='заранее выбрать папку с исходными файлами .xyz',
    )
    parser.add_argument(
        '--output-dir',
        type=existing_directory,
        help='заранее выбрать существующую папку для результатов',
    )
    parser.add_argument(
        '--smoke-test',
        action='store_true',
        help='создать все экраны, проверить ресурсы и завершиться',
    )
    parser.add_argument('--smoke-ml-dir', type=existing_directory, help=argparse.SUPPRESS)
    return parser.parse_known_args(arguments)


def apply_initial_directories(
    window: MainWindow,
    input_directory: Path | None,
    output_directory: Path | None,
) -> None:
    preprocessing = next(
        (
            screen
            for screen in window.screens
            if isinstance(screen, PreprocessingScreen)
        ),
        None,
    )
    if preprocessing is None:
        return
    if input_directory is not None:
        preprocessing.load_directory(str(input_directory))
    if output_directory is not None:
        preprocessing.load_output_directory(str(output_directory))


def main() -> None:
    prepare_qt_runtime()
    arguments, qt_arguments = parse_application_arguments(sys.argv[1:])
    app = QApplication([sys.argv[0], *qt_arguments])
    apply_application_style(app)
    window = MainWindow()
    apply_initial_directories(
        window,
        arguments.input_dir,
        arguments.output_dir,
    )
    if arguments.smoke_test:
        from PySide6.QtCore import QThreadPool
        from fuse_scene import find_runs
        from resources import BASE_DIR, ML_DIR
        find_runs(BASE_DIR / 'assets' / 'fusion')
        for script in ('fuse_scene.py', 'fusion_inference.py', 'compare_scene.py', 'predict_scene.py'):
            if not (ML_DIR / script).is_file():
                raise FileNotFoundError(script)
        if arguments.smoke_ml_dir:
            from ml_smoke import check_prediction
            check_prediction(arguments.smoke_ml_dir)
        app.processEvents()
        window.close()
        QThreadPool.globalInstance().waitForDone()
        return
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
