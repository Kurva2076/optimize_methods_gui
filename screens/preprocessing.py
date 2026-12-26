from pathlib import Path
from stat import S_ISREG

from lib.pipeline import FileProcessingResult
from PySide6.QtCore import QEvent, QSize, Qt, QThread, QTimer, Slot
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from card import apply_shadow, create_card
from point_cloud_viewer import PointCloudViewerDialog
from popups.preprocessing_info_popup import PreprocessingInfoPopup
from resources import icon
from screens.base import BaseScreen
from studio_index import LatestRead
from ui_components import DropZone, RotatingIcon, StyledProgressBar
from workers import OptimizationWorker


def _input_files(directory: str) -> list[tuple[Path, int]]:
    files = []
    for path in Path(directory).iterdir():
        if path.suffix.lower() != '.xyz':
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        if S_ISREG(stat.st_mode):
            files.append((path, stat.st_size))
    return sorted(files)


def _tinted_icon(name: str, color: str, size: QSize) -> QIcon:
    pixmap = icon(name).pixmap(size)
    painter = QPainter(pixmap)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    painter.fillRect(pixmap.rect(), QColor(color))
    painter.end()
    return QIcon(pixmap)


_LIGHT_SCREEN_STYLES = """
QLabel#screenTitle, QLabel#cardTitle, QLabel#dropZonePrimary,
QLabel#filesCountLabel, QLabel#statusTitle {
    color: #171717;
}
QLabel#screenSubtitle, QLabel#cardDescription, QLabel#dropZoneSecondary,
QLabel#pathCaption, QLabel#statusDesc {
    color: #737B89;
}
QTableWidget#preprocessingFileTable {
    selection-background-color: #E7EFFF;
    selection-color: #245FE5;
}
QTableWidget#preprocessingFileTable::item:selected {
    background: #E7EFFF;
    color: #245FE5;
}
"""


_DARK_SCREEN_STYLES = """
QCheckBox {
    color: #D8E2F0;
}
QCheckBox:disabled {
    color: #9BAAC0;
}
QCheckBox::indicator:unchecked {
    background: #0F192A;
    border-color: #7188A8;
}
QLabel#screenTitle, QLabel#cardTitle, QLabel#dropZonePrimary,
QLabel#filesCountLabel, QLabel#statusTitle {
    color: #E6EDF7;
}
QLabel#screenSubtitle, QLabel#cardDescription, QLabel#dropZoneSecondary,
QLabel#pathCaption, QLabel#statusDesc {
    color: #9BAAC0;
}
QLabel#pathLabel {
    background: #0F192A;
    color: #D8E2F0;
    border-color: #263752;
}
QFrame#statusContainer {
    background: #0F192A;
    border-color: #263752;
}
QTableWidget#preprocessingFileTable {
    background: #0F192A;
    color: #D8E2F0;
    border-color: #2C3E59;
    selection-background-color: #244A87;
    selection-color: #FFFFFF;
}
QTableWidget#preprocessingFileTable::item {
    background: #0F192A;
    color: #D8E2F0;
    border-bottom: 1px solid #24344D;
}
QTableWidget#preprocessingFileTable::item:selected {
    background: #18325F;
    color: #73A2FF;
}
QTableWidget#preprocessingFileTable QHeaderView::section {
    background: #162238;
    color: #AEBBD0;
    border-color: #2C3E59;
}
QPushButton#iconButton {
    background: #18263C;
    color: #D8E2F0;
    border-color: #344762;
}
QProgressBar {
    background: #263752;
    color: #D8E2F0;
    border-color: #263752;
}
"""


class PreprocessingScreen(BaseScreen):
    step_title = 'Предобработка'
    title = 'Предобработка данных'
    subtitle = 'Загрузите файлы с облаками точек и запустите оптимизацию данных'

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._dark_theme_applied: bool | None = None
        self._apply_theme()

    def init_state(self) -> None:
        self._directory = LatestRead(self)
        self._directory.ready.connect(self._directory_ready)
        self._directory.failed.connect(self._directory_failed)
        self._preparing = False
        self._rows = []
        self._row_timer = QTimer(self)
        self._row_timer.setSingleShot(True)
        self._row_timer.timeout.connect(self._append_rows)
        self.input_dir = ''
        self.output_dir = ''
        self.all_files: list[Path] = []
        self._time_items: dict[Path, QTableWidgetItem] = {}
        self.preprocessing_info: list[dict] = []
        self._files: tuple[Path, ...] = ()
        self._pending: list[tuple[FileProcessingResult, float, bool]] = []
        self._errors: list[str] = []
        self._reused = 0
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(80)
        self._flush_timer.timeout.connect(self._flush_results)
        self._thread: QThread | None = None
        self._worker: OptimizationWorker | None = None
        self._viewer_windows: set[PointCloudViewerDialog] = set()

        self.rotation_angle = 0
        self.rotation_timer = QTimer(self)
        self.rotation_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.rotation_timer.setInterval(16)
        self.rotation_timer.timeout.connect(self.rotate_status_icon)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (
            event.type() == QEvent.Type.StyleChange
            and hasattr(self, '_dark_theme_applied')
        ):
            self._apply_theme()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._apply_theme()

    def _apply_theme(self) -> None:
        application = QApplication.instance()
        dark = application is not None and application.property('studioTheme') == 'dark'
        if dark == self._dark_theme_applied:
            return

        self._dark_theme_applied = dark
        self.setStyleSheet(_DARK_SCREEN_STYLES if dark else _LIGHT_SCREEN_STYLES)
        self._icon_color = '#D8E2F0' if dark else '#253047'
        self.progress_bar.setProperty('textColor', '#D8E2F0' if dark else '#343A46')
        self.progress_bar.update()
        self._set_card_icon(self.files_card, 'folder.svg')
        self._set_card_icon(self.save_card, 'gear.svg')
        self.output_button.setIcon(
            _tinted_icon('loupe-search.svg', self._icon_color, QSize(20, 20))
        )
        self.status_icon_label.pixmap = _tinted_icon(
            'circle.svg', self._icon_color, QSize(32, 32)
        ).pixmap(QSize(32, 32))
        self.status_icon_label.update()
        self._refresh_remove_icons()

    def _set_card_icon(self, card: QFrame, icon_name: str) -> None:
        title_layout = card.layout().itemAt(0).layout()
        icon_label = title_layout.itemAt(0).widget()
        icon_label.setPixmap(
            _tinted_icon(icon_name, self._icon_color, QSize(32, 32)).pixmap(QSize(32, 32))
        )

    def _refresh_remove_icons(self) -> None:
        close_icon = _tinted_icon('close.svg', self._icon_color, QSize(14, 14))
        for row in range(self.file_table.rowCount()):
            if item := self.file_table.item(row, 4):
                item.setIcon(close_icon)

    def build_content(self, layout: QVBoxLayout) -> None:
        columns = QHBoxLayout()
        columns.setSpacing(20)
        columns.addWidget(self._build_files_card(), 1)

        right = QVBoxLayout()
        right.setSpacing(20)
        right.addWidget(self._build_save_card())
        right.addWidget(self._build_status_card(), 1)
        columns.addLayout(right, 1)

        layout.addLayout(columns, 1)

    def _build_files_card(self) -> QFrame:
        card, layout = create_card(
            '1. Выбор файлов',
            'Выберите папку с исходными данными (можно несколько файлов).',
            icon_name='folder.svg',
        )
        self.files_card = card
        layout.addSpacing(5)

        self.drop_zone = drop_zone = DropZone(callback=self.load_directory)
        drop_zone.setObjectName('dropZone')
        drop_zone.setMinimumHeight(120)
        drop_layout = QVBoxLayout(drop_zone)
        drop_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        drop_text1 = QLabel('Перетащите папку сюда')
        drop_text1.setObjectName('dropZonePrimary')
        drop_text2 = QLabel('или выберите вручную')
        drop_text2.setObjectName('dropZoneSecondary')

        self.input_button = QPushButton('Выберите папку')
        self.input_button.setObjectName('primaryButton')
        self.input_button.setFixedWidth(180)
        self.input_button.clicked.connect(self.select_input_dir)

        drop_layout.addWidget(drop_text1, alignment=Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(drop_text2, alignment=Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(self.input_button, alignment=Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(drop_zone)
        layout.addSpacing(10)
        apply_shadow(drop_zone, blur=15, y_offset=3, alpha=25)

        self.files_count_label = QLabel('Выбранные файлы (0)')
        self.files_count_label.setObjectName('filesCountLabel')
        self.files_count_label.setStyleSheet('font-weight: bold; font-size: 14px;')
        files_header = QHBoxLayout()
        files_header.setSpacing(12)
        files_header.addWidget(self.files_count_label)
        files_header.addStretch(1)

        self.additional_info_button = QPushButton("Статистика")
        self.additional_info_button.setToolTip("Дополнительная информация о предобработке файлов")
        self.additional_info_button.setObjectName("primaryButton")
        self.additional_info_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.additional_info_button.setEnabled(False)
        self.additional_info_button.clicked.connect(self.show_additional_info)
        files_header.addWidget(self.additional_info_button)

        self.viewer_button = QPushButton('Открыть в 3D')
        self.viewer_button.setObjectName('secondaryButton')
        self.viewer_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.viewer_button.setEnabled(False)
        self.viewer_button.setToolTip(
            'Открыть выбранный файл или первый файл из списка в 3D-просмотрщике'
        )
        self.viewer_button.clicked.connect(self.open_3d_viewer)
        files_header.addWidget(self.viewer_button)
        layout.addLayout(files_header)

        self.file_table = QTableWidget()
        self.file_table.setObjectName('preprocessingFileTable')
        self.file_table.setColumnCount(5)
        self.file_table.setHorizontalHeaderLabels(['Имя файла', 'Формат', 'Размер', 'Время обработки', ''])
        header = self.file_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 5):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setResizeContentsPrecision(24)
        self.file_table.setIconSize(QSize(14, 14))
        self.file_table.cellClicked.connect(self._cell_clicked)
        self.file_table.verticalHeader().setVisible(False)
        self.file_table.setShowGrid(False)
        self.file_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.file_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.file_table)

        return card

    def _build_save_card(self) -> QFrame:
        card, layout = create_card(
            '2. Параметры сохранения',
            'Настройки сохранения данных.',
            icon_name='gear.svg',
        )
        self.save_card = card
        layout.setSpacing(8)
        layout.setContentsMargins(18, 16, 18, 16)

        path_label = QLabel('Папка для хранения результатов')
        path_label.setObjectName('pathCaption')
        path_label.setStyleSheet('font-size: 13px;')
        layout.addWidget(path_label)

        path_row = QHBoxLayout()
        self.output_label = QLabel('Папка не выбрана')
        self.output_label.setObjectName('pathLabel')
        self.output_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.output_label.setTextFormat(Qt.TextFormat.PlainText)
        apply_shadow(self.output_label, blur=12, y_offset=2, alpha=25)

        self.output_button = QPushButton()
        self.output_button.setObjectName('iconButton')
        self.output_button.setFixedSize(38, 38)
        self.output_button.setIcon(icon('loupe-search.svg'))
        self.output_button.setIconSize(QSize(20, 20))
        self.output_button.clicked.connect(self.select_output_dir)

        path_row.addWidget(self.output_label, 1)
        path_row.addWidget(self.output_button)
        layout.addLayout(path_row)
        self.resume_box = QCheckBox('Продолжать с последнего сохранения')
        self.resume_box.setToolTip(
            'Включите перед первым запуском и при продолжении. В папке результатов '
            'сохранится журнал. Пропускаются только файлы, для которых совпадают '
            'контрольные суммы исходника и результата.'
        )
        layout.addWidget(self.resume_box)
        self.optimize_button = QPushButton('Оптимизировать данные')
        self.optimize_button.setObjectName('primaryButton')
        self.optimize_button.setMinimumHeight(40)
        self.optimize_button.clicked.connect(self.start_optimization)
        layout.addWidget(self.optimize_button)

        return card

    def _build_status_card(self) -> QFrame:
        card, layout = create_card(
            '3. Статус обработки',
            'Здесь будет отображаться ход выполнения и результат.',
        )

        self.status_card = card
        self.status_container = status_container = QFrame()
        status_container.setObjectName('statusContainer')
        status_container.setMinimumHeight(80)
        container_layout = QHBoxLayout(status_container)
        container_layout.setContentsMargins(20, 15, 20, 15)
        container_layout.setSpacing(15)

        status_pixmap: QPixmap = icon('circle.svg').pixmap(QSize(32, 32))
        self.status_icon_label = RotatingIcon(status_pixmap)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(2)
        text_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.status_title = QLabel('Ожидает запуска')
        self.status_title.setObjectName('statusTitle')
        self.status_desc = QLabel('Загрузите файлы и запустите оптимизацию данных.')
        self.status_desc.setObjectName('statusDesc')
        self.status_desc.setWordWrap(True)
        self.status_desc.setTextFormat(Qt.TextFormat.PlainText)
        text_layout.addWidget(self.status_title)
        text_layout.addWidget(self.status_desc)

        container_layout.addWidget(self.status_icon_label)
        container_layout.addLayout(text_layout, 1)

        apply_shadow(status_container, blur=15, y_offset=3, alpha=25)
        layout.addWidget(status_container)

        self.progress_bar = StyledProgressBar()
        self.progress_bar.setFixedHeight(25)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat('Ожидание: %p%')
        layout.addWidget(self.progress_bar)

        layout.addStretch(1)
        return card

    def load_directory(self, directory: str) -> None:
        if self.is_busy():
            return
        self._row_timer.stop()
        self._rows = []
        self.input_dir = directory
        self._preparing = True
        self._set_controls_enabled(False)
        self.all_files.clear()
        self._time_items.clear()
        self.file_table.setRowCount(0)
        self._update_count()
        self._reset_results()
        self.progress_bar.setFormat('Подготовка списка…')
        self.status_title.setText('Подготовка списка файлов…')
        self.status_desc.setText('Поиск файлов XYZ и чтение размеров.')
        self._directory.start(_input_files, directory)

    @Slot(str)
    def _directory_failed(self, error: str) -> None:
        self._preparing = False
        self.input_dir = ''
        self._set_controls_enabled(True)
        self.progress_bar.setFormat('Ошибка чтения')
        self.status_title.setText('Не удалось открыть папку')
        self.status_desc.setText(error)

    @Slot(object)
    def _directory_ready(self, rows) -> None:
        self._rows = rows
        self.all_files = [path for path, _ in rows]
        self._append_rows()

    def select_input_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, 'Выберите папку с файлами .xyz')
        if directory:
            self.load_directory(directory)

    def select_output_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, 'Выберите папку для результатов')
        if directory:
            self.load_output_directory(directory)

    def load_output_directory(self, directory: str) -> None:
        if self.is_busy():
            return
        if self._files and self.output_dir != directory:
            self._reset_results()
        self.output_dir = directory
        self.output_label.setText(directory)
        self.output_label.setToolTip(directory)

    @Slot(int, int)
    def _cell_clicked(self, row: int, column: int) -> None:
        if column == 4 and not self.is_busy() and not self._preparing:
            self.remove_file(self.file_table.item(row, 4).data(Qt.ItemDataRole.UserRole))

    def remove_file(self, file_path: Path) -> None:
        if self.is_busy() or self._preparing or file_path not in self._time_items:
            return
        item = self._time_items.pop(file_path)
        self.file_table.removeRow(item.row())
        if self._files:
            self._reset_results()
        self._update_count()

    def _reset_results(self) -> None:
        """Сводка и статистика относятся к конкретному списку и папке назначения."""
        self._files = ()
        self.preprocessing_info.clear()
        self._errors.clear()
        self._reused = 0
        for item in self._time_items.values():
            item.setText('—')
            item.setToolTip('')
        self.additional_info_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat('Ожидание: %p%')
        self.status_title.setText('Ожидает запуска')
        self.status_desc.setText('Проверьте параметры сохранения и запустите оптимизацию.')

    def _update_count(self) -> None:
        self.files_count_label.setText(f'Выбранные файлы ({len(self._time_items)})')
        self.viewer_button.setEnabled(not self._preparing and bool(self._time_items))

    @Slot()
    def _append_rows(self) -> None:
        # Qt-виджеты создаём только в GUI, уступая управление между порциями.
        start = self.file_table.rowCount()
        end = min(start + 128, len(self._rows))
        self.file_table.setRowCount(end)
        close_icon = _tinted_icon('close.svg', self._icon_color, QSize(14, 14))
        for row in range(start, end):
            path, size = self._rows[row]
            size_kb = size / 1024
            size = f'{size_kb / 1024:.1f} МБ' if size_kb >= 1024 else f'{size_kb:.1f} КБ'
            for column, text in enumerate((path.name, path.suffix.lower(), size)):
                self.file_table.setItem(row, column, QTableWidgetItem(text))
            elapsed = QTableWidgetItem('—')
            self.file_table.setItem(row, 3, elapsed)
            self._time_items[path] = elapsed
            remove = QTableWidgetItem(close_icon, '')
            remove.setData(Qt.ItemDataRole.UserRole, path)
            remove.setToolTip('Исключить из обработки')
            self.file_table.setItem(row, 4, remove)
        self._update_count()
        if end < len(self._rows):
            self.status_desc.setText(f'Подготовлено {end} из {len(self._rows)}')
            self._row_timer.start(0)
            return
        self._rows = []
        self._preparing = False
        self._set_controls_enabled(True)
        self.progress_bar.setFormat('Ожидание: %p%')
        self.status_title.setText('Ожидает запуска' if end else 'Нет файлов XYZ')
        self.status_desc.setText('Проверьте параметры сохранения и запустите оптимизацию.'
                                 if end else 'Выберите другую папку с исходными файлами.')

    def open_3d_viewer(self) -> None:
        files_to_show = tuple(self._time_items)
        if not files_to_show:
            self._show_message(
                QMessageBox.Icon.Warning,
                'Нет файлов',
                'Сначала выберите папку с файлами облака точек.',
            )
            return

        selected_row = self.file_table.currentRow()
        initial_path = (
            files_to_show[selected_row]
            if 0 <= selected_row < len(files_to_show)
            else files_to_show[0]
        )
        viewer = PointCloudViewerDialog(initial_path, self)
        viewer.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._viewer_windows.add(viewer)
        viewer.destroyed.connect(
            lambda _object=None, window=viewer: self._viewer_windows.discard(window)
        )
        viewer.showMaximized()

    def _set_controls_enabled(self, enabled: bool) -> None:
        self.optimize_button.setEnabled(enabled)
        self.drop_zone.setEnabled(enabled)
        self.resume_box.setEnabled(enabled)
        self.output_button.setEnabled(enabled)
        self.viewer_button.setEnabled(enabled and bool(self._time_items))
        # При изменении одной ячейки Qt иначе пересчитывает ширины столбцов
        # и заново растеризует целые карточки для тени (включая анимацию).
        mode = QHeaderView.ResizeMode
        for column in range(1, 5):
            self.file_table.horizontalHeader().setSectionResizeMode(
                column, mode.ResizeToContents if enabled else mode.Fixed
            )
        self.file_table.setColumnHidden(4, not enabled)
        for card in (self.files_card, self.status_card, self.status_container):
            card.graphicsEffect().setEnabled(enabled)

    def start_optimization(self) -> None:
        if self._preparing or self.is_busy() or self._thread is not None:
            return
        if not self.input_dir:
            self._show_message(QMessageBox.Icon.Warning, 'Не выбрана папка', 'Сначала выберите папку с исходными файлами.')
            return

        if not self.output_dir:
            self._show_message(QMessageBox.Icon.Warning, 'Не выбрана папка', 'Сначала выберите папку для результатов.')
            return

        input_path = Path(self.input_dir).resolve()
        output_path = Path(self.output_dir).resolve()
        if (
            input_path == output_path
            or input_path in output_path.parents
            or output_path in input_path.parents
        ):
            self._show_message(QMessageBox.Icon.Warning, 'Некорректные папки', 'Выбери две разные папки, не вложенные друг в друга.')
            return

        if not self.all_files:
            self._show_message(QMessageBox.Icon.Warning, 'Нет файлов', 'В выбранной папке нет файлов .xyz.')
            return

        if not self._time_items:
            self._show_message(QMessageBox.Icon.Warning, 'Нет файлов', 'Все файлы исключены из обработки.')
            return

        self._set_controls_enabled(False)
        self._reset_results()
        self._files = tuple(self._time_items)
        self._show_progress()
        self.progress_bar.setFormat('Обработка: %p%')
        self.rotation_angle = 0
        self.status_icon_label.set_angle(0)
        self.rotation_timer.start()
        self.set_busy(True)

        thread = QThread(self)
        worker = OptimizationWorker(self._files, self.output_dir, self.resume_box.isChecked())
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.file_processed.connect(self._queue_result)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(self.optimization_finished)
        worker.failed.connect(self.optimization_failed)

        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_thread_finished)

        self._thread = thread
        self._worker = worker
        thread.start()

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None

    @Slot(object, float, bool)
    def _queue_result(self, result: FileProcessingResult, elapsed: float, reused: bool) -> None:
        self._pending.append((result, elapsed, reused))
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    @Slot()
    def _flush_results(self) -> None:
        self._flush_timer.stop()
        for result, elapsed, reused in self._pending:
            item = self._time_items[result.input_path]
            self.preprocessing_info.append(dict(result.to_dict(), reused=reused))
            if reused:
                self._reused += 1
                item.setText('Проверено')
            elif result.success:
                item.setText(f'{elapsed:.2f} с')
            else:
                self._errors.append(f'{result.input_path.name}: {result.error}')
                item.setText('Ошибка')
                item.setToolTip(result.error or 'Не удалось обработать файл')
        self._pending.clear()
        self._show_progress()

    def _progress_summary(self) -> str:
        done = len(self.preprocessing_info)
        saved = done - len(self._errors) - self._reused
        message = f'Обработано {done} из {len(self._files)} · Сохранено {saved} · Ошибок {len(self._errors)}'
        if self._reused:
            message += f' · Уже готово {self._reused}'
        return message

    def _show_progress(self) -> None:
        done = len(self.preprocessing_info)
        total = len(self._files)
        message = self._progress_summary()
        if done < total:
            self.status_title.setText('Идёт обработка…')
            name = self._files[done].name
            message += '\n' + self.status_desc.fontMetrics().elidedText(
                name, Qt.TextElideMode.ElideMiddle, max(180, self.status_desc.width())
            )
        self.status_desc.setText(message)
        self.progress_bar.setValue(done * 100 // total)

    def show_additional_info(self) -> None:
        if not self.preprocessing_info:
            return
        row = self.file_table.currentRow()
        if row >= len(self.preprocessing_info):
            self._show_message(QMessageBox.Icon.Information, 'Статистика', 'Обработка этого файла не завершена.')
            return
        current = self.file_table.item(row, 0) if row >= 0 else None
        popup = PreprocessingInfoPopup(
            self.preprocessing_info, self, selected=current.text() if current else ''
        )
        popup.exec()
        popup.deleteLater()

    def _show_message(
        self,
        icon_type: QMessageBox.Icon,
        title: str,
        text: str,
    ) -> None:
        message = QMessageBox(
            icon_type,
            title,
            text,
            QMessageBox.StandardButton.Ok,
            self,
        )
        if self._dark_theme_applied:
            message.setStyleSheet(
                'QMessageBox { background-color: #111B2E; color: #E6EDF7; }'
                'QMessageBox QLabel { color: #E6EDF7; }'
            )
        message.exec()

    def rotate_status_icon(self) -> None:
        self.rotation_angle = (self.rotation_angle + 6) % 360
        self.status_icon_label.set_angle(self.rotation_angle)

    def stop_status_animation(self) -> None:
        self.rotation_timer.stop()
        self.rotation_angle = 0
        self.status_icon_label.set_angle(0)

    def _end_processing(self) -> None:
        self._flush_results()
        self._set_controls_enabled(True)
        self.stop_status_animation()
        self.additional_info_button.setEnabled(bool(self.preprocessing_info))
        self.set_busy(False)

    @Slot()
    def optimization_finished(self) -> None:
        self._end_processing()
        self.progress_bar.setFormat('Завершено: %p%')
        title = 'Обработка завершена с ошибками' if self._errors else 'Оптимизация успешно завершена'
        self.status_title.setText(title)
        report = self.status_desc.text()
        if self._errors:
            report += '\n\n' + '\n'.join(self._errors[:5])
            if len(self._errors) > 5:
                report += '\nОстальные ошибки доступны в подсказках таблицы.'
        if not self.isVisible():
            return
        self._show_message(
            QMessageBox.Icon.Warning if self._errors else QMessageBox.Icon.Information,
            title,
            f'{report}\n\nПапка результатов:\n{self.output_dir}',
        )

    @Slot(str)
    def optimization_failed(self, error: str) -> None:
        self._end_processing()
        self.progress_bar.setFormat('Ошибка обработки')
        self.status_title.setText('Обработка остановлена')
        # После остановки нет «следующего» файла. Причина остаётся на экране
        # и после закрытия диалога, и при возвращении с другой вкладки.
        self.status_desc.setText(f'{self._progress_summary()}\n{error}')
        if not self.isVisible():
            return
        self._show_message(
            QMessageBox.Icon.Critical,
            'Ошибка оптимизации',
            f'{self.status_desc.text()}\nПапка результатов:\n{self.output_dir}',
        )
