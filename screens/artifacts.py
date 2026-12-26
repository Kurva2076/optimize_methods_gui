"""Документы, модели и логи ML Studio, сгруппированные по прогонам."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QTextOption
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QHeaderView,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from hpo_core.data import TARGET_TITLES
from screens.studio import StudioPage, panel, title_label
from studio_data import ArtifactInfo, human_bytes, read_text_preview
from studio_index import LatestRead
from studio_widgets import ProjectPathLabel, action_icon, open_in_file_manager

CATEGORIES = ('Документы', 'Модели', 'Логи')


class AdvancedArtifactsPage(StudioPage):
    test_model_requested = Signal(str)

    def __init__(self, context, parent: QWidget | None = None) -> None:
        super().__init__(context, parent)
        self._root: Path | None = None
        context.index.changed.connect(self._index_changed)
        context.index.failed.connect(self._failed)
        self._reader = LatestRead(self)
        self._reader.ready.connect(self._loaded)
        self._reader.failed.connect(self._failed)
        self._copy_reader = LatestRead(self)
        self._copy_reader.ready.connect(self._copy_text)
        self._copy_reader.failed.connect(self._copy_failed)
        self._reload_requested = False
        self.artifacts: tuple[ArtifactInfo, ...] = ()
        self._selection: dict[str, Path] = {}
        self._current: ArtifactInfo | None = None
        self._text = ''

        refresh = QPushButton('Обновить')
        refresh.setObjectName('secondaryButton')
        refresh.clicked.connect(lambda: self.refresh(force=True))
        self.add_header('Артефакты', 'Отчёты и журналы прогонов, обученные и встроенные модели.', [refresh])
        row = QHBoxLayout()
        self.tabs = QButtonGroup(self)
        for index, name in enumerate(CATEGORIES):
            button = QPushButton(name)
            button.setCheckable(True)
            button.setObjectName('segmentButton')
            row.addWidget(button)
            self.tabs.addButton(button, index)
        self.tabs.button(0).setChecked(True)
        self.tabs.idClicked.connect(self._display)
        row.addStretch()
        self.status = title_label('', 'mutedText')
        row.addWidget(self.status)
        self.root.addLayout(row)

        self.body = QStackedWidget()
        self.root.addWidget(self.body, 1)
        files = QWidget()
        layout = QHBoxLayout(files)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        left, tree_layout = panel()
        tree_layout.addWidget(title_label('Прогоны'))
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(18)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tree.setUniformRowHeights(True)
        self.tree.currentItemChanged.connect(self._choose_file)
        self._style_tree(context.theme)
        context.theme_changed.connect(self._style_tree)
        tree_layout.addWidget(self.tree)
        layout.addWidget(left, 1)

        right, preview_layout = panel()
        heading = QHBoxLayout()
        self.heading = title_label('Предпросмотр')
        self.heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.addWidget(self.heading)
        heading.addStretch()
        self.copy = QPushButton('Копировать')
        self.copy.setObjectName('secondaryButton')
        self.copy.clicked.connect(self._copy_file)
        self.copy.setToolTip('Копировать весь файл, включая скрытую часть предпросмотра')
        heading.addWidget(self.copy)
        self.open_file = QPushButton('Открыть файл')
        self.open_file.setObjectName('secondaryButton')
        action_icon(self.open_file, 'open', context)
        self.open_file.clicked.connect(self._open_selected)
        heading.addWidget(self.open_file)
        preview_layout.addLayout(heading)
        self.file_path = ProjectPathLabel()
        self.file_path.setObjectName('mutedText')
        preview_layout.addWidget(self.file_path)
        self.preview = QStackedWidget()
        self.markdown = QTextBrowser()
        self.markdown.setObjectName('artifactMarkdown')
        self.markdown.setOpenExternalLinks(True)
        self.markdown.setWordWrapMode(QTextOption.WrapMode.WordWrap)
        self.plain = QPlainTextEdit()
        self.plain.setReadOnly(True)
        self.plain.setObjectName('artifactPreview')
        self.preview.addWidget(self.markdown)
        self.preview.addWidget(self.plain)
        preview_layout.addWidget(self.preview, 1)
        layout.addWidget(right, 2)
        self.body.addWidget(files)

        models, models_layout = panel()
        self.models = QTableWidget(0, 7)
        self.models.setHorizontalHeaderLabels(
            ('Модель / прогон', 'Источник', 'Класс', 'Признаки', 'F1 (val)', 'Размер', 'Путь')
        )
        self.models.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.models.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.models.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.models.setShowGrid(False)
        self.models.setWordWrap(False)
        self.models.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.models.verticalHeader().hide()
        self.models.verticalHeader().setDefaultSectionSize(38)
        header = self.models.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        for column in (0, 6):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        self.models.currentCellChanged.connect(self._choose_model)
        models_layout.addWidget(self.models)
        actions = QHBoxLayout()
        self.model_path = ProjectPathLabel()
        self.model_path.setObjectName('mutedText')
        actions.addWidget(self.model_path, 1)
        self.copy_path = QPushButton('Копировать путь')
        self.copy_path.setObjectName('secondaryButton')
        self.copy_path.clicked.connect(self._copy_path)
        actions.addWidget(self.copy_path)
        self.folder = QPushButton('Открыть папку')
        self.folder.setObjectName('secondaryButton')
        action_icon(self.folder, 'folder-open', context)
        self.folder.clicked.connect(self._open_selected)
        actions.addWidget(self.folder)
        self.test_button = QPushButton('Тестировать')
        self.test_button.setObjectName('primaryButton')
        action_icon(self.test_button, 'testing', context)
        self.test_button.clicked.connect(self._test_model)
        actions.addWidget(self.test_button)
        models_layout.addLayout(actions)
        self.body.addWidget(models)
        self._display()

    def on_project_changed(self, root: Path) -> None:
        # Основное окно вызывает refresh при активации. Не рендерим тяжёлый
        # отчёт в фоне, когда пользователь выбирает проект или датасет.
        if root != self._root:
            self._reader.cancel()
            self._copy_reader.cancel()
            self._root = None
        if self.isVisible():
            self.refresh()

    def _style_tree(self, theme: str) -> None:
        dark = theme == 'dark'
        text = '#D8E2F0' if dark else '#253047'
        accent = '#90B8FF' if dark else '#245FE5'
        selected = '#18325F' if dark else '#E7EFFF'
        hover = '#203458' if dark else '#F1F5FB'
        suffix = '-dark' if dark else ''
        self.tree.setStyleSheet(f"""
            QTreeWidget {{ background: transparent; border: none; color: {text}; outline: none; show-decoration-selected: 0; }}
            QTreeWidget::item {{ padding: 8px 6px; border-radius: 0; }}
            QTreeWidget::item:hover {{ background: {hover}; }}
            QTreeWidget::item:selected {{ background: {selected}; color: {accent}; }}
            QTreeWidget::branch:selected {{ background: transparent; }}
            QTreeWidget::branch:has-children:closed {{ image: url(pcicons:expand{suffix}.svg); }}
            QTreeWidget::branch:has-children:open {{ image: url(pcicons:collapse{suffix}.svg); }}
        """)

    def refresh(self, *, force=False) -> None:
        root = self.context.project_root
        if root != self._root:
            self._root = root
            self.artifacts = ()
            self._selection.clear()
            for index, name in enumerate(CATEGORIES):
                self.tabs.button(index).setText(name)
            self.tree.clear()
            self.models.setRowCount(0)
            self._display()
        if root is None:
            self.status.setText('Откройте проект')
            return
        index = self.context.index
        if force:
            self._reload_requested = True
        if force or index.snapshot.root != root:
            index.refresh(force=force)
        self._index_changed()

    def _index_changed(self):
        index = self.context.index
        if self._root is None or index.snapshot.root != self._root:
            return
        if index.busy:
            self.status.setText('Обновление…')
        elif self._reload_requested or index.snapshot.artifacts != self.artifacts:
            self._scanned(index.snapshot.artifacts)
        else:
            self.status.clear()

    @Slot(str)
    def _failed(self, error: str) -> None:
        self.status.setText('Ошибка чтения')
        self.status.setToolTip(error)

    @Slot(object)
    def _scanned(self, artifacts: tuple[ArtifactInfo, ...]) -> None:
        self.status.clear()
        self.status.setToolTip('')
        visible = CATEGORIES[self.tabs.checkedId()]
        previous = [entry for entry in self.artifacts if entry.category == visible]
        self.artifacts = artifacts
        for index, name in enumerate(CATEGORIES):
            count = sum(item.category == name for item in artifacts)
            self.tabs.button(index).setText(f'{name} · {count}')
        reload_file = self._reload_requested
        self._reload_requested = False
        if previous != [entry for entry in artifacts if entry.category == visible]:
            self._display()
        elif reload_file and visible != 'Модели':
            # Внешняя замена файла может сохранить и размер, и дату изменения.
            self._choose_file(self.tree.currentItem())

    def _display(self) -> None:
        self._reader.cancel()
        self._copy_reader.cancel()
        category = CATEGORIES[self.tabs.checkedId()]
        entries = [item for item in self.artifacts if item.category == category]
        selected = self._selection.get(category)
        if category == 'Модели':
            self.body.setCurrentIndex(1)
            self._populate_models(entries, selected)
            return
        self.body.setCurrentIndex(0)
        self.tree.blockSignals(True)
        self.tree.clear()
        groups = {}
        current = None
        for entry in sorted(entries, key=lambda a: (a.run_name, a.path.name != 'report.md', a.title)):
            if entry.run_name not in groups:
                group = QTreeWidgetItem(self.tree, [entry.run_name])
                font = group.font(0)
                font.setBold(True)
                group.setFont(0, font)
                group.setToolTip(0, entry.run_name)
                group.setExpanded(True)
                groups[entry.run_name] = group
            child = QTreeWidgetItem(groups[entry.run_name], [entry.title])
            child.setData(0, Qt.ItemDataRole.UserRole, entry)
            child.setToolTip(0, str(entry.path))
            if current is None or entry.path == selected:
                current = child
        self.tree.setCurrentItem(current)
        self.tree.blockSignals(False)
        self._choose_file(current)

    def _populate_models(self, entries: list[ArtifactInfo], selected: Path | None) -> None:
        self.models.blockSignals(True)
        self.models.setRowCount(len(entries))
        current = -1
        for row, entry in enumerate(entries):
            if current < 0 or entry.path == selected:
                current = row
            name = entry.title
            if entry.source == 'Прогон' and name != entry.run_name:
                name = f'{entry.run_name} / {name}'
            values = (
                name, entry.source, TARGET_TITLES.get(entry.target, entry.target or '—'),
                entry.features or '—', f'{entry.f1:.4f}' if entry.f1 is not None else '—',
                human_bytes(entry.bytes_on_disk), str(entry.path),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, entry)
                if column == 4 and entry.f1 is not None:
                    item.setToolTip(f'F1 на валидации при обучении модели: {value}')
                else:
                    item.setToolTip(value)
                self.models.setItem(row, column, item)
        self.models.setCurrentCell(current, 0)
        self.models.blockSignals(False)
        self._choose_model(current)

    def _choose_model(self, row: int) -> None:
        item = self.models.item(row, 0)
        self._current = item.data(Qt.ItemDataRole.UserRole) if item else None
        for button in (self.test_button, self.copy_path, self.folder):
            button.setEnabled(self._current is not None)
        if self._current:
            self._selection['Модели'] = self._current.path
            self.model_path.set_path(str(self._current.path))
        else:
            self.model_path.set_path('Нет доступных моделей')

    def _choose_file(self, item: QTreeWidgetItem | None) -> None:
        entry = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        self._reader.cancel()
        self._copy_reader.cancel()
        self._current = entry
        self._text = ''
        self.copy.setEnabled(False)
        self.open_file.setEnabled(entry is not None)
        self.file_path.setVisible(entry is not None)
        self.preview.setCurrentWidget(self.plain)
        if entry is None:
            self.heading.setText('Предпросмотр')
            self.plain.setPlainText('Выберите файл в группе.' if item else 'Файлов пока нет.')
            return
        self._selection[entry.category] = entry.path
        self.heading.setText({'report.md': 'Отчёт', 'data_summary.md': 'Данные'}.get(entry.path.name, 'Предпросмотр'))
        self.file_path.set_path(str(entry.path))
        self.plain.setPlainText('Загрузка…')
        self._reader.start(read_text_preview, entry.path)

    @Slot(object)
    def _loaded(self, text: str) -> None:
        entry = self._current
        if entry is None:
            return
        self._text = text
        self.copy.setEnabled(True)
        if entry.category == 'Документы':
            # Для таблиц в отчётах раскладываем текст один раз после загрузки.
            document = self.markdown.document()
            document.setLayoutEnabled(False)
            try:
                self.markdown.setMarkdown(text)
                self.preview.setCurrentWidget(self.markdown)
            finally:
                document.setLayoutEnabled(True)
        else:
            self.plain.setPlainText(text)
            self.preview.setCurrentWidget(self.plain)
            self.plain.verticalScrollBar().setValue(self.plain.verticalScrollBar().maximum())

    def _copy_file(self) -> None:
        if self._current is not None:
            self.copy.setEnabled(False)
            self._copy_reader.start(self._current.path.read_text, 'utf-8', 'replace')

    @Slot(object)
    def _copy_text(self, text: str) -> None:
        QApplication.clipboard().setText(text)
        self.copy.setEnabled(True)

    @Slot(str)
    def _copy_failed(self, error: str) -> None:
        self.copy.setEnabled(True)
        self._failed(error)

    def _open_selected(self) -> None:
        if self._current:
            path = self._current.path
            open_in_file_manager(path.parent if self._current.category == 'Модели' else path)

    def _copy_path(self) -> None:
        if self._current:
            QApplication.clipboard().setText(str(self._current.path))

    def _test_model(self) -> None:
        if self._current:
            self.test_model_requested.emit(str(self._current.path))
