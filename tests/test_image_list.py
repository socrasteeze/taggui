"""Tests for the image list layouts and the directory scan behind the list."""
import pytest
from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QIcon, QPixmap

from models.image_list_model import (BACKUP_DIRECTORY_NAME, ImageListModel,
                                     get_file_paths)
from models.proxy_image_list_model import ProxyImageListModel
from widgets.image_list import COLUMN_CELL_PADDING, ImageList


@pytest.fixture
def image_list():
    model = ImageListModel(image_list_image_width=200, tag_separator=', ')
    proxy = ProxyImageListModel(model, None, ', ')
    model.proxy_image_list_model = proxy
    image_list = ImageList(proxy, ', ', 200)
    image_list.resize(600, 600)
    # The list only gets its real size once the window is shown.
    image_list.show()
    yield image_list
    image_list.close()


def load(image_list, make_image, dimensions_list):
    model = image_list.proxy_image_list_model.sourceModel()
    model.beginResetModel()
    model.images = [make_image(f'image_{index}.png', ['standing'], dimensions)
                    for index, dimensions in enumerate(dimensions_list)]
    model.endResetModel()
    return model


def cells(image_list) -> list:
    """The on-screen rectangle of every image, in order."""
    proxy = image_list.proxy_image_list_model
    return [image_list.list_view.visualRect(proxy.index(row, 0))
            for row in range(proxy.rowCount())]


MIXED_DIMENSIONS = [(832, 1216), (1216, 832), (1024, 1024), (640, 1536),
                    (1536, 640), (1024, 1024), (832, 1216)]


@pytest.mark.parametrize('narrow', [False, True], ids=['normal', 'minimum'])
@pytest.mark.parametrize('shape', ['4:3', '1:1', '2:3'])
@pytest.mark.parametrize('columns', [2, 3, 4, 5, 6])
def test_a_column_layout_puts_that_many_images_in_every_row(
        image_list, make_image, columns, shape, narrow):
    image_list.view_mode_combo_box.setCurrentText(f'{columns} columns')
    image_list.cell_shape_combo_box.setCurrentText(shape)
    load(image_list, make_image, MIXED_DIMENSIONS)

    viewport = image_list.list_view.viewport()
    if narrow:
        original_width = viewport.width()
        image_list.resize(image_list.minimumSizeHint().width(), 600)
        assert viewport.width() < original_width

    image_cells = cells(image_list)
    assert image_cells[0].left() == 0
    # Allow one reserved pixel and the rounding of each cell's width.
    last_right = image_cells[columns - 1].right()
    assert viewport.width() - columns - 1 <= last_right < viewport.width()

    tops = [cell.top() for cell in image_cells]
    for row, top in enumerate(tops):
        assert top == tops[row - row % columns]
        if row >= columns:
            assert top > tops[row - columns]


@pytest.mark.parametrize('dimensions_list, aspect_ratio', [
    ([(832, 1216), (896, 1152), (1024, 1024)], 2 / 3),
    ([(1216, 832), (1152, 896), (1024, 1024)], 4 / 3),
    ([(1024, 1024), (1000, 1100), (1216, 832)], 1),
    ([], 1),
])
def test_auto_shape_is_the_one_closest_to_the_typical_image(
        image_list, make_image, dimensions_list, aspect_ratio):
    image_list.set_view_mode('3 columns')
    load(image_list, make_image, dimensions_list)
    assert image_list.list_view.cell_aspect_ratio == pytest.approx(
        aspect_ratio)


@pytest.mark.parametrize('shape, aspect_ratio', [('4:3', 4 / 3), ('1:1', 1),
                                                 ('2:3', 2 / 3)])
def test_a_picked_shape_overrides_the_folders_typical_image(
        image_list, make_image, clean_settings, shape, aspect_ratio):
    image_list.set_view_mode('3 columns')
    load(image_list, make_image, [(832, 1216), (1216, 832), (1216, 832)])
    image_list.cell_shape_combo_box.setCurrentText(shape)
    assert image_list.list_view.cell_aspect_ratio == pytest.approx(
        aspect_ratio)
    assert clean_settings.value('image_list_cell_shape') == shape
    # A picked shape survives loading another folder.
    load(image_list, make_image, [(1024, 1024)])
    assert image_list.list_view.cell_aspect_ratio == pytest.approx(
        aspect_ratio)


def test_the_shape_picker_is_only_enabled_for_column_layouts(image_list):
    image_list.set_view_mode('List')
    assert not image_list.cell_shape_combo_box.isEnabled()
    image_list.set_view_mode('2 columns')
    assert image_list.cell_shape_combo_box.isEnabled()


@pytest.mark.parametrize('shape, aspect_ratio', [('4:3', 4 / 3),
                                                 ('2:3', 2 / 3)])
def test_a_fixed_shape_gives_identical_cells_of_that_shape(
        image_list, make_image, shape, aspect_ratio):
    image_list.set_view_mode('2 columns')
    image_list.cell_shape_combo_box.setCurrentText(shape)
    load(image_list, make_image, MIXED_DIMENSIONS)
    list_view = image_list.list_view
    assert {cell.size() for cell in cells(image_list)} == {
        list_view.gridSize()}
    image_size = list_view.gridSize() - QSize(
        COLUMN_CELL_PADDING,
        COLUMN_CELL_PADDING + list_view.fontMetrics().height())
    assert image_size.width() / image_size.height() == pytest.approx(
        aspect_ratio, abs=0.02)


def test_a_thumbnail_is_cropped_to_fill_a_fixed_cell(image_list, make_image):
    """A wide thumbnail must leave no empty band in a portrait cell."""
    image_list.set_view_mode('2 columns')
    image_list.cell_shape_combo_box.setCurrentText('2:3')
    model = load(image_list, make_image, [(832, 1216)])
    pixmap = QPixmap(200, 50)
    pixmap.fill(QColor('red'))
    model.thumbnail_cache.set(model.images[0].path, QIcon(pixmap))
    list_view = image_list.list_view
    image = list_view.viewport().grab().toImage()
    padding = COLUMN_CELL_PADDING // 2
    image_rect = cells(image_list)[0].adjusted(
        padding, padding, -padding,
        -padding - list_view.fontMetrics().height())
    for y in (image_rect.top() + 3, image_rect.center().y(),
              image_rect.bottom() - 3):
        assert image.pixelColor(image_rect.center().x(), y) == QColor('red')


class TestJustifiedRows:
    """The 1:1 shape: whole images in Flickr-style rows."""

    @pytest.fixture
    def row(self, image_list, make_image):
        image_list.set_view_mode('3 columns')
        image_list.cell_shape_combo_box.setCurrentText('1:1')
        load(image_list, make_image, [(600, 1200), (1200, 600), (900, 900),
                                      (1000, 1000)])
        return image_list

    def image_sizes(self, image_list) -> list[QSize]:
        text_height = image_list.list_view.fontMetrics().height()
        return [cell.size() - QSize(COLUMN_CELL_PADDING,
                                    COLUMN_CELL_PADDING + text_height)
                for cell in cells(image_list)]

    def test_the_images_of_a_row_share_one_height(self, row):
        heights = [size.height() for size in self.image_sizes(row)[:3]]
        assert len(set(heights)) == 1

    def test_every_image_keeps_its_own_shape(self, row):
        sizes = self.image_sizes(row)[:3]
        for size, aspect_ratio in zip(sizes, (0.5, 2, 1)):
            assert size.width() / size.height() == pytest.approx(
                aspect_ratio, abs=0.03)

    def test_a_row_fills_the_width_of_the_list(self, row):
        row_cells = cells(row)[:3]
        viewport_width = row.list_view.viewport().width()
        assert row_cells[0].left() == 0
        # Within a few pixels of rounding of the right edge.
        assert viewport_width - 5 <= row_cells[2].right() < viewport_width

    def test_a_row_that_is_not_full_does_not_stretch(self, row):
        """The last image is alone; it is sized as one of three squares."""
        last = self.image_sizes(row)[3]
        assert last.width() < row.list_view.viewport().width() / 2
        assert last.width() == pytest.approx(last.height(), abs=1)

    def test_the_rows_follow_the_width_of_the_list(self, row):
        before = self.image_sizes(row)[0]
        row.resize(900, 600)
        # Let the relayout that the resize scheduled run.
        row.list_view.viewport().grab()
        assert self.image_sizes(row)[0].width() > before.width()


def test_leaving_a_column_layout_restores_the_plain_list(image_list):
    image_list.set_view_mode('3 columns')
    image_list.cell_shape_combo_box.setCurrentText('2:3')
    image_list.set_view_mode('List')
    assert not image_list.list_view.gridSize().isValid()
    assert image_list.list_view.iconSize() == QSize(200, 600)


def test_the_layout_picker_drives_the_view_and_is_saved(image_list,
                                                         clean_settings):
    image_list.view_mode_combo_box.setCurrentText('2 columns')
    assert image_list.list_view.columns == 2
    assert clean_settings.value('image_list_view_mode') == '2 columns'


def test_a_view_mode_saved_by_an_older_version_is_recognised(clean_settings):
    clean_settings.setValue('image_list_view_mode', 'grid')
    model = ImageListModel(image_list_image_width=200, tag_separator=', ')
    image_list = ImageList(ProxyImageListModel(model, None, ', '), ', ', 200)
    assert image_list.view_mode_combo_box.currentText() == 'Grid'


def test_the_directory_scan_recurses_and_skips_the_backup_directory(tmp_path):
    (tmp_path / 'sub').mkdir()
    (tmp_path / BACKUP_DIRECTORY_NAME).mkdir()
    kept = [tmp_path / 'a.png', tmp_path / 'a.txt', tmp_path / 'sub' / 'b.png']
    for path in kept + [tmp_path / BACKUP_DIRECTORY_NAME / 'c.png']:
        path.touch()
    assert get_file_paths(tmp_path) == set(kept)
