import sys
from collections.abc import Iterable
from pathlib import Path

from PySide6.QtCore import QDir
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QStyleFactory

BASE_DIR = Path(__file__).resolve().parent
# В корне распакованного EXE лежат расширения Python GUI (_ctypes.pyd и др.).
# Python 3.11 ставит папку скрипта первой в sys.path, поэтому ML-код изолирован.
ML_DIR = BASE_DIR / 'ml_runtime' if getattr(sys, 'frozen', False) else BASE_DIR
IMAGES_DIR = BASE_DIR / 'assets' / 'images'
ICONS_DIR = BASE_DIR / 'assets' / 'icons'
STYLES_DIR = BASE_DIR / 'assets' / 'styles'
DATA_DIR = BASE_DIR / 'data'
STYLE_FILES = [
    STYLES_DIR / 'styles.qss',
    STYLES_DIR / 'styles_shell.qss',
    STYLES_DIR / 'styles_studio.qss',
    STYLES_DIR / 'styles_popup.qss',
    STYLES_DIR / 'styles_training.qss',
    STYLES_DIR / 'styles_viewer.qss',
]


def load_styles(style_files: Iterable[Path] | None = None) -> str:
    """Загрузить все QSS-файлы или явно сообщить о неполной сборке."""
    QDir.setSearchPaths('pcicons', [str(ICONS_DIR)])
    selected_files = tuple(STYLE_FILES if style_files is None else style_files)
    missing_files = [path for path in selected_files if not path.is_file()]
    if missing_files:
        missing = ', '.join(str(path) for path in missing_files)
        raise FileNotFoundError(f'Не найдены файлы стилей приложения: {missing}')
    return '\n'.join(path.read_text(encoding='utf-8') for path in selected_files)


def apply_application_style(app: QApplication) -> None:
    """Применить одинаковую базовую тему Qt на macOS, Windows и Linux."""
    fusion_style = QStyleFactory.create('Fusion')
    if fusion_style is None:
        raise RuntimeError('В установленной версии Qt отсутствует стиль Fusion.')
    app.setStyle(fusion_style)
    app.setStyleSheet(load_styles())


def image_path(name: str) -> Path:
    return IMAGES_DIR / name


def studio_icon_path(name: str) -> Path:
    return ICONS_DIR / name


def icon(name: str) -> QIcon:
    return QIcon(str(image_path(name)))
