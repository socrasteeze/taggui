import shutil
from enum import Enum
from functools import reduce
from operator import or_
from pathlib import Path

from statistics import median

from PySide6.QtCore import (QFile, QItemSelection, QItemSelectionModel,
                            QItemSelectionRange, QModelIndex, QRect, QRectF,
                            QSize, QUrl, Qt, Signal, Slot)
from PySide6.QtGui import QDesktopServices, QPainter, QPainterPath
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDockWidget,
                               QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListView, QMenu, QMessageBox, QStyle,
                               QStyledItemDelegate, QVBoxLayout, QWidget)
from pyparsing import (CaselessKeyword, CaselessLiteral, Group, OpAssoc,
                       ParseException, QuotedString, Suppress, Word,
                       infix_notation, nums, one_of, printables)

from models.proxy_image_list_model import ProxyImageListModel
from utils.image import Image
from utils.settings import DEFAULT_SETTINGS, get_settings
from utils.settings_widgets import SettingsComboBox
from utils.utils import get_confirmation_dialog_reply, pluralize


def replace_filter_wildcards(filter_: str | list) -> str | list:
    """
    Replace escaped wildcard characters to make them compatible with the
    `fnmatch` module.
    """
    if isinstance(filter_, str):
        filter_ = filter_.replace(r'\*', '[*]').replace(r'\?', '[?]')
        return filter_
    replaced_filter = []
    for element in filter_:
        replaced_element = replace_filter_wildcards(element)
        replaced_filter.append(replaced_element)
    return replaced_filter


class FilterLineEdit(QLineEdit):
    def __init__(self):
        super().__init__()
        self.setPlaceholderText('Filter Images')
        self.setStyleSheet('padding: 8px;')
        self.setClearButtonEnabled(True)
        optionally_quoted_string = (QuotedString(quote_char='"', esc_char='\\')
                                    | QuotedString(quote_char="'",
                                                   esc_char='\\')
                                    | Word(printables, exclude_chars='()'))
        string_filter_keys = ['tag', 'caption', 'name', 'path']
        string_filter_expressions = [Group(CaselessLiteral(key) + Suppress(':')
                                           + optionally_quoted_string)
                                     for key in string_filter_keys]
        comparison_operator = one_of('= == != < > <= >=')
        number_filter_keys = ['tags', 'chars', 'tokens']
        number_filter_expressions = [Group(CaselessLiteral(key) + Suppress(':')
                                           + comparison_operator + Word(nums))
                                     for key in number_filter_keys]
        string_filter_expressions = reduce(or_, string_filter_expressions)
        number_filter_expressions = reduce(or_, number_filter_expressions)
        filter_expressions = (string_filter_expressions
                              | number_filter_expressions
                              | optionally_quoted_string)
        self.filter_text_parser = infix_notation(
            filter_expressions,
            # Operator, number of operands, associativity.
            [(CaselessKeyword('NOT'), 1, OpAssoc.RIGHT),
             (CaselessKeyword('AND'), 2, OpAssoc.LEFT),
             (CaselessKeyword('OR'), 2, OpAssoc.LEFT)])

    def parse_filter_text(self) -> list | str | None:
        filter_text = self.text()
        if not filter_text:
            self.setStyleSheet('padding: 8px;')
            return None
        try:
            filter_ = self.filter_text_parser.parse_string(
                filter_text, parse_all=True).as_list()[0]
            filter_ = replace_filter_wildcards(filter_)
            self.setStyleSheet('padding: 8px;')
            return filter_
        except ParseException:
            # Change the background color when the filter text is invalid.
            if self.palette().color(self.backgroundRole()).lightness() < 128:
                # Dark red for dark mode.
                self.setStyleSheet('padding: 8px; background-color: #442222;')
            else:
                # Light red for light mode.
                self.setStyleSheet('padding: 8px; background-color: #ffdddd;')
            return None


# Image list layouts, and the fixed column count of those that have one.
COLUMN_COUNTS = {f'{count} columns': count for count in range(2, 7)}
VIEW_MODES = ['List', 'Grid', *COLUMN_COUNTS]
# Gap between neighbouring thumbnails in a fixed-column layout.
COLUMN_CELL_PADDING = 12
# Thumbnail shapes of a fixed-column layout, as width / height. Every cell
# gets the same one; `None` picks the one closest to the folder's typical
# image.
CELL_SHAPES = {'Auto shape': None, '4:3': 4 / 3, '1:1': 1, '2:3': 2 / 3}


class SelectionMode(str, Enum):
    DEFAULT = 'Default'
    TOGGLE = 'Toggle'


class ColumnCellDelegate(QStyledItemDelegate):
    """
    Draws the items of a fixed-column layout as tidy cells: a thumbnail with
    the file name on one line under it. The cells are either identical, or
    justified rows of whole images. The default drawing leaves ragged rows and
    captions at different heights.
    """

    def sizeHint(self, option, index) -> QSize:
        view = self.parent()
        if not view.columns:
            return super().sizeHint(option, index)
        if view.gridSize().isValid():
            return view.gridSize()
        return view.get_justified_cell_size(index)

    def paint(self, painter: QPainter, option, index):
        view = self.parent()
        if not view.columns:
            super().paint(painter, option, index)
            return
        painter.save()
        painter.setRenderHints(QPainter.RenderHint.Antialiasing
                               | QPainter.RenderHint.SmoothPixmapTransform)
        padding = COLUMN_CELL_PADDING // 2
        palette = option.palette
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if is_selected or option.state & QStyle.StateFlag.State_MouseOver:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(palette.highlight() if is_selected
                             else palette.midlight())
            painter.drawRoundedRect(option.rect.adjusted(1, 1, -1, -1), 6, 6)
        metrics = option.fontMetrics
        image_rect = option.rect.adjusted(padding, padding, -padding,
                                          -padding - metrics.height())
        clip_path = QPainterPath()
        clip_path.addRoundedRect(QRectF(image_rect), 4, 4)
        painter.setClipPath(clip_path)
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        sizes = icon.availableSizes() if icon else []
        if sizes:
            # Fill the cell and crop the overflow evenly from both sides. A
            # justified cell already has the image's shape, so nothing of it
            # is lost there.
            pixmap = icon.pixmap(sizes[0]).scaled(
                image_rect.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation)
            painter.drawPixmap(
                image_rect.topLeft(), pixmap,
                QRect((pixmap.width() - image_rect.width()) // 2,
                      (pixmap.height() - image_rect.height()) // 2,
                      image_rect.width(), image_rect.height()))
        else:
            # The thumbnail is still loading.
            painter.fillRect(image_rect, palette.midlight())
        painter.setClipping(False)
        # The display text is the file name, then the tags on a second line.
        name = (index.data(Qt.ItemDataRole.DisplayRole) or '').partition(
            '\n')[0]
        text_rect = QRect(image_rect.left(), image_rect.bottom() + 1,
                          image_rect.width(), metrics.height())
        painter.setPen(palette.highlightedText().color() if is_selected
                       else palette.text().color())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter,
                         metrics.elidedText(name,
                                            Qt.TextElideMode.ElideMiddle,
                                            text_rect.width()))
        painter.restore()


class ImageListView(QListView):
    tags_paste_requested = Signal(list, list)
    directory_reload_requested = Signal()

    def __init__(self, parent, proxy_image_list_model: ProxyImageListModel,
                 tag_separator: str, image_width: int):
        super().__init__(parent)
        self.proxy_image_list_model = proxy_image_list_model
        self.tag_separator = tag_separator
        self.setModel(proxy_image_list_model)
        self.setWordWrap(True)
        # If the actual height of the image is greater than 3 times the width,
        # the image will be scaled down to fit.
        self.setIconSize(QSize(image_width, image_width * 3))
        self.columns = 0
        self.cell_aspect_ratio = 1
        self.fixed_cell_aspect_ratio = None
        self.setItemDelegate(ColumnCellDelegate(self))
        proxy_image_list_model.modelReset.connect(
            self.update_cell_aspect_ratio)

        invert_selection_action = self.addAction('Invert Selection')
        invert_selection_action.setShortcut('Ctrl+I')
        invert_selection_action.triggered.connect(self.invert_selection)
        copy_tags_action = self.addAction('Copy Tags')
        copy_tags_action.setShortcut('Ctrl+C')
        copy_tags_action.triggered.connect(
            self.copy_selected_image_tags)
        paste_tags_action = self.addAction('Paste Tags')
        paste_tags_action.setShortcut('Ctrl+V')
        paste_tags_action.triggered.connect(
            self.paste_tags)
        self.copy_file_names_action = self.addAction('Copy File Name')
        self.copy_file_names_action.setShortcut('Ctrl+Alt+C')
        self.copy_file_names_action.triggered.connect(
            self.copy_selected_image_file_names)
        self.copy_paths_action = self.addAction('Copy Path')
        self.copy_paths_action.setShortcut('Ctrl+Shift+C')
        self.copy_paths_action.triggered.connect(
            self.copy_selected_image_paths)
        self.move_images_action = self.addAction('Move Images to...')
        self.move_images_action.setShortcut('Ctrl+M')
        self.move_images_action.triggered.connect(
            self.move_selected_images)
        self.copy_images_action = self.addAction('Copy Images to...')
        self.copy_images_action.setShortcut('Ctrl+Shift+M')
        self.copy_images_action.triggered.connect(
            self.copy_selected_images)
        self.delete_images_action = self.addAction('Delete Images')
        # Setting the shortcut to `Del` creates a conflict with tag deletion.
        self.delete_images_action.setShortcut('Ctrl+Del')
        self.delete_images_action.triggered.connect(
            self.delete_selected_images)
        self.open_image_action = self.addAction('Open Image in Default App')
        self.open_image_action.setShortcut('Ctrl+O')
        self.open_image_action.triggered.connect(self.open_image)

        self.context_menu = QMenu(self)
        self.context_menu.addAction('Select All Images', self.selectAll,
                                    shortcut='Ctrl+A')
        self.context_menu.addAction(invert_selection_action)
        self.context_menu.addSeparator()
        self.context_menu.addAction(copy_tags_action)
        self.context_menu.addAction(paste_tags_action)
        self.context_menu.addAction(self.copy_file_names_action)
        self.context_menu.addAction(self.copy_paths_action)
        self.context_menu.addSeparator()
        self.context_menu.addAction(self.move_images_action)
        self.context_menu.addAction(self.copy_images_action)
        self.context_menu.addAction(self.delete_images_action)
        self.context_menu.addAction(self.open_image_action)
        self.selectionModel().selectionChanged.connect(
            self.update_context_menu_actions)

    def contextMenuEvent(self, event):
        self.context_menu.exec_(event.globalPos())

    def set_columns(self, columns: int):
        """
        Show thumbnails in a fixed number of equal-width columns that follow
        the width of the list. 0 leaves the layout to the view mode.
        """
        self.columns = columns
        # A scroll bar that comes and goes would change the available width
        # and, with it, the layout that decides whether it is needed.
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn if columns
            else Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.update_cell_aspect_ratio()
        self.fit_columns()

    @Slot()
    def update_cell_aspect_ratio(self):
        """
        Give every cell of a fixed-column layout one shape: the chosen one, or
        else the one closest to the folder's typical image, so that as little
        as possible is cropped.
        """
        if self.fixed_cell_aspect_ratio:
            self.cell_aspect_ratio = self.fixed_cell_aspect_ratio
        else:
            images = self.proxy_image_list_model.sourceModel().images
            aspect_ratios = [image.dimensions[0] / image.dimensions[1]
                             for image in images
                             if image.dimensions and image.dimensions[1]]
            typical_aspect_ratio = (median(aspect_ratios) if aspect_ratios
                                    else 1)
            self.cell_aspect_ratio = min(
                filter(None, CELL_SHAPES.values()),
                key=lambda aspect_ratio: abs(aspect_ratio
                                             - typical_aspect_ratio))
        if self.columns:
            self.fit_columns()

    def fit_columns(self):
        if not self.columns:
            self.setGridSize(QSize())
            return
        if self.cell_aspect_ratio == 1:
            # Justified rows: each cell gets its size from the delegate.
            self.setGridSize(QSize())
            self.scheduleDelayedItemsLayout()
            return
        # One pixel short of the full width, or the last column wraps.
        cell_width = (self.viewport().width() - 1) // self.columns
        image_width = max(cell_width - COLUMN_CELL_PADDING, 1)
        image_height = round(image_width / self.cell_aspect_ratio)
        # One line under the thumbnail for the file name.
        self.setGridSize(QSize(
            cell_width, image_height + self.fontMetrics().height()
            + COLUMN_CELL_PADDING))

    def get_justified_cell_size(self, index: QModelIndex) -> QSize:
        """
        The cell of an image in a Flickr-style justified row: the images of a
        row are shown whole at one height, chosen so that together they fill
        the width of the list.
        """
        model = index.model()
        first_row = index.row() - index.row() % self.columns
        aspect_ratios = []
        for row in range(first_row,
                         min(first_row + self.columns, model.rowCount())):
            dimensions = model.index(row, 0).data(
                Qt.ItemDataRole.UserRole).dimensions
            aspect_ratio = (dimensions[0] / dimensions[1]
                            if dimensions and dimensions[1] else 1)
            # Clamped so one extreme image cannot squeeze the rest of its row.
            aspect_ratios.append(min(max(aspect_ratio, 1 / 3), 3))
        # A last row that is not full is sized as if squares completed it.
        total_aspect_ratio = (sum(aspect_ratios) + self.columns
                              - len(aspect_ratios))
        # One pixel short of the full width, or the last column wraps.
        images_width = (self.viewport().width() - 1
                        - self.columns * COLUMN_CELL_PADDING)
        image_height = max(images_width / total_aspect_ratio, 1)
        return QSize(
            int(aspect_ratios[index.row() - first_row] * image_height)
            + COLUMN_CELL_PADDING,
            int(image_height) + self.fontMetrics().height()
            + COLUMN_CELL_PADDING)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.columns:
            self.fit_columns()

    @Slot()
    def invert_selection(self):
        selected_proxy_rows = {index.row() for index in self.selectedIndexes()}
        all_proxy_rows = set(range(self.proxy_image_list_model.rowCount()))
        unselected_proxy_rows = all_proxy_rows - selected_proxy_rows
        first_unselected_proxy_row = min(unselected_proxy_rows, default=0)
        item_selection = QItemSelection()
        for row in unselected_proxy_rows:
            item_selection.append(
                QItemSelectionRange(self.proxy_image_list_model.index(row, 0)))
        self.setCurrentIndex(self.model().index(first_unselected_proxy_row, 0))
        self.selectionModel().select(
            item_selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    def get_selected_images(self) -> list[Image]:
        selected_image_proxy_indices = self.selectedIndexes()
        selected_images = [index.data(Qt.ItemDataRole.UserRole)
                           for index in selected_image_proxy_indices]
        return selected_images

    @Slot()
    def copy_selected_image_tags(self):
        selected_images = self.get_selected_images()
        selected_image_captions = [self.tag_separator.join(image.tags)
                                   for image in selected_images]
        QApplication.clipboard().setText('\n'.join(selected_image_captions))

    def get_selected_image_indices(self) -> list[QModelIndex]:
        selected_image_proxy_indices = self.selectedIndexes()
        selected_image_indices = [
            self.proxy_image_list_model.mapToSource(proxy_index)
            for proxy_index in selected_image_proxy_indices]
        return selected_image_indices

    @Slot()
    def paste_tags(self):
        selected_image_count = len(self.selectedIndexes())
        if selected_image_count > 1:
            reply = get_confirmation_dialog_reply(
                title='Paste Tags',
                question=f'Paste tags to {selected_image_count} selected '
                         f'images?')
            if reply != QMessageBox.StandardButton.Yes:
                return
        tags = QApplication.clipboard().text().split(self.tag_separator)
        selected_image_indices = self.get_selected_image_indices()
        self.tags_paste_requested.emit(tags, selected_image_indices)

    @Slot()
    def copy_selected_image_file_names(self):
        selected_images = self.get_selected_images()
        selected_image_file_names = [image.path.name
                                     for image in selected_images]
        QApplication.clipboard().setText('\n'.join(selected_image_file_names))

    @Slot()
    def copy_selected_image_paths(self):
        selected_images = self.get_selected_images()
        selected_image_paths = [str(image.path) for image in selected_images]
        QApplication.clipboard().setText('\n'.join(selected_image_paths))

    @Slot()
    def move_selected_images(self):
        selected_images = self.get_selected_images()
        selected_image_count = len(selected_images)
        caption = (f'Select directory to move {selected_image_count} selected '
                   f'{pluralize("Image", selected_image_count)} and '
                   f'{pluralize("caption", selected_image_count)} to')
        settings = get_settings()
        move_directory_path = QFileDialog.getExistingDirectory(
            parent=self, caption=caption,
            dir=settings.value('directory_path', type=str))
        if not move_directory_path:
            return
        move_directory_path = Path(move_directory_path)
        for image in selected_images:
            try:
                image.path.replace(move_directory_path / image.path.name)
                caption_file_path = image.path.with_suffix('.txt')
                if caption_file_path.exists():
                    caption_file_path.replace(
                        move_directory_path / caption_file_path.name)
            except OSError:
                QMessageBox.critical(self, 'Error',
                                     f'Failed to move {image.path} to '
                                     f'{move_directory_path}.')
        self.directory_reload_requested.emit()

    @Slot()
    def copy_selected_images(self):
        selected_images = self.get_selected_images()
        selected_image_count = len(selected_images)
        caption = (f'Select directory to copy {selected_image_count} selected '
                   f'{pluralize("Image", selected_image_count)} and '
                   f'{pluralize("caption", selected_image_count)} to')
        settings = get_settings()
        copy_directory_path = QFileDialog.getExistingDirectory(
            parent=self, caption=caption,
            dir=settings.value('directory_path', type=str))
        if not copy_directory_path:
            return
        copy_directory_path = Path(copy_directory_path)
        for image in selected_images:
            try:
                shutil.copy(image.path, copy_directory_path)
                caption_file_path = image.path.with_suffix('.txt')
                if caption_file_path.exists():
                    shutil.copy(caption_file_path, copy_directory_path)
            except OSError:
                QMessageBox.critical(self, 'Error',
                                     f'Failed to copy {image.path} to '
                                     f'{copy_directory_path}.')

    @Slot()
    def delete_selected_images(self):
        selected_images = self.get_selected_images()
        selected_image_count = len(selected_images)
        title = f'Delete {pluralize("Image", selected_image_count)}'
        question = (f'Delete {selected_image_count} selected '
                    f'{pluralize("image", selected_image_count)} and '
                    f'{"its" if selected_image_count == 1 else "their"} '
                    f'{pluralize("caption", selected_image_count)}?')
        reply = get_confirmation_dialog_reply(title, question)
        if reply != QMessageBox.StandardButton.Yes:
            return
        for image in selected_images:
            image_file = QFile(image.path)
            if not image_file.moveToTrash():
                QMessageBox.critical(self, 'Error',
                                     f'Failed to delete {image.path}.')
            caption_file_path = image.path.with_suffix('.txt')
            caption_file = QFile(caption_file_path)
            if caption_file.exists():
                if not caption_file.moveToTrash():
                    QMessageBox.critical(self, 'Error',
                                         f'Failed to delete '
                                         f'{caption_file_path}.')
        self.directory_reload_requested.emit()

    @Slot()
    def open_image(self):
        selected_images = self.get_selected_images()
        image_path = selected_images[0].path
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(image_path)))

    @Slot()
    def update_context_menu_actions(self):
        selected_image_count = len(self.selectedIndexes())
        copy_file_names_action_name = (
            f'Copy File {pluralize("Name", selected_image_count)}')
        copy_paths_action_name = (f'Copy '
                                  f'{pluralize("Path", selected_image_count)}')
        move_images_action_name = (
            f'Move {pluralize("Image", selected_image_count)} to...')
        copy_images_action_name = (
            f'Copy {pluralize("Image", selected_image_count)} to...')
        delete_images_action_name = (
            f'Delete {pluralize("Image", selected_image_count)}')
        self.copy_file_names_action.setText(copy_file_names_action_name)
        self.copy_paths_action.setText(copy_paths_action_name)
        self.move_images_action.setText(move_images_action_name)
        self.copy_images_action.setText(copy_images_action_name)
        self.delete_images_action.setText(delete_images_action_name)
        self.open_image_action.setVisible(selected_image_count == 1)


class ImageList(QDockWidget):
    def __init__(self, proxy_image_list_model: ProxyImageListModel,
                 tag_separator: str, image_width: int):
        super().__init__()
        self.proxy_image_list_model = proxy_image_list_model
        # Each `QDockWidget` needs a unique object name for saving its state.
        self.setObjectName('image_list')
        self.setWindowTitle('Images')
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea
                             | Qt.DockWidgetArea.RightDockWidgetArea)

        self.filter_line_edit = FilterLineEdit()
        selection_mode_layout = QHBoxLayout()
        self.selection_mode_combo_box = SettingsComboBox(
            key='image_list_selection_mode')
        self.selection_mode_combo_box.addItems(list(SelectionMode))
        # The two pickers share the row equally and have no labels, so the
        # tooltips say what they are.
        self.selection_mode_combo_box.setToolTip('Selection mode')
        selection_mode_layout.addWidget(self.selection_mode_combo_box,
                                        stretch=1)
        saved_view_mode = get_settings().value(
            'image_list_view_mode',
            defaultValue=DEFAULT_SETTINGS['image_list_view_mode'], type=str)
        self.view_mode_combo_box = SettingsComboBox(
            key='image_list_view_mode')
        self.view_mode_combo_box.addItems(VIEW_MODES)
        self.view_mode_combo_box.setToolTip('Layout')
        # Settings saved by earlier versions are lower case.
        self.view_mode_combo_box.setCurrentIndex(max(
            self.view_mode_combo_box.findText(
                saved_view_mode, Qt.MatchFlag.MatchFixedString), 0))
        selection_mode_layout.addWidget(self.view_mode_combo_box, stretch=1)
        self.cell_shape_combo_box = SettingsComboBox(
            key='image_list_cell_shape')
        self.cell_shape_combo_box.addItems(list(CELL_SHAPES))
        self.cell_shape_combo_box.setToolTip(
            'Thumbnail shape in the column layouts. 4:3 and 2:3 crop the '
            'image to fill identical cells; 1:1 shows whole images in '
            'justified rows.')
        selection_mode_layout.addWidget(self.cell_shape_combo_box, stretch=1)
        self.list_view = ImageListView(self, proxy_image_list_model,
                                       tag_separator, image_width)
        self.image_index_label = QLabel()
        # A container widget is required to use a layout with a `QDockWidget`.
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(self.filter_line_edit)
        layout.addLayout(selection_mode_layout)
        layout.addWidget(self.list_view)
        layout.addWidget(self.image_index_label)
        self.setWidget(container)

        self.selection_mode_combo_box.currentTextChanged.connect(
            self.set_selection_mode)
        self.set_selection_mode(self.selection_mode_combo_box.currentText())
        self.view_mode_combo_box.currentTextChanged.connect(
            self.set_view_mode)
        self.cell_shape_combo_box.currentTextChanged.connect(
            self.set_cell_shape)
        self.set_cell_shape(self.cell_shape_combo_box.currentText())

    def set_cell_shape(self, shape: str):
        self.list_view.fixed_cell_aspect_ratio = CELL_SHAPES.get(shape)
        self.list_view.update_cell_aspect_ratio()

    def set_selection_mode(self, selection_mode: str):
        if selection_mode == SelectionMode.DEFAULT:
            self.list_view.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection)
        elif selection_mode == SelectionMode.TOGGLE:
            self.list_view.setSelectionMode(
                QAbstractItemView.SelectionMode.MultiSelection)

    def set_view_mode(self, mode: str):
        """Switch between the list, free-flowing grid and column layouts."""
        if mode.lower() != 'list':
            self.list_view.setViewMode(QListView.ViewMode.IconMode)
            self.list_view.setWrapping(True)
            self.list_view.setFlow(QListView.Flow.LeftToRight)
            self.list_view.setResizeMode(QListView.ResizeMode.Adjust)
            self.list_view.setWordWrap(False)
            # Show filename only under thumbnails in grid mode.
            self.list_view.setUniformItemSizes(False)
        else:
            self.list_view.setViewMode(QListView.ViewMode.ListMode)
            self.list_view.setWrapping(False)
            self.list_view.setFlow(QListView.Flow.TopToBottom)
            self.list_view.setWordWrap(True)
            self.list_view.setUniformItemSizes(False)
        self.list_view.set_columns(COLUMN_COUNTS.get(mode, 0))
        # The shape only applies to the column layouts.
        self.cell_shape_combo_box.setEnabled(mode in COLUMN_COUNTS)

    @Slot()
    def update_image_index_label(self, proxy_image_index: QModelIndex):
        image_count = self.proxy_image_list_model.rowCount()
        unfiltered_image_count = (self.proxy_image_list_model.sourceModel()
                                  .rowCount())
        label_text = f'Image {proxy_image_index.row() + 1} / {image_count}'
        if image_count != unfiltered_image_count:
            label_text += f' ({unfiltered_image_count} total)'
        self.image_index_label.setText(label_text)

    @Slot()
    def go_to_previous_image(self):
        if self.list_view.selectionModel().currentIndex().row() == 0:
            return
        self.list_view.clearSelection()
        previous_image_index = self.proxy_image_list_model.index(
            self.list_view.selectionModel().currentIndex().row() - 1, 0)
        self.list_view.setCurrentIndex(previous_image_index)

    @Slot()
    def go_to_next_image(self):
        if (self.list_view.selectionModel().currentIndex().row()
                == self.proxy_image_list_model.rowCount() - 1):
            return
        self.list_view.clearSelection()
        next_image_index = self.proxy_image_list_model.index(
            self.list_view.selectionModel().currentIndex().row() + 1, 0)
        self.list_view.setCurrentIndex(next_image_index)

    @Slot()
    def jump_to_first_untagged_image(self):
        """
        Select the first image that has no tags, or the last image if all
        images are tagged.
        """
        proxy_image_index = None
        for proxy_image_index in range(self.proxy_image_list_model.rowCount()):
            image: Image = self.proxy_image_list_model.data(
                self.proxy_image_list_model.index(proxy_image_index, 0),
                Qt.ItemDataRole.UserRole)
            if not image.tags:
                break
        if proxy_image_index is None:
            return
        self.list_view.clearSelection()
        self.list_view.setCurrentIndex(
            self.proxy_image_list_model.index(proxy_image_index, 0))

    def get_selected_image_indices(self) -> list[QModelIndex]:
        return self.list_view.get_selected_image_indices()
