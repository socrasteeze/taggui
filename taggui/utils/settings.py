import os

from PySide6.QtCore import QSettings

# Defaults for settings that are accessed from multiple places.
DEFAULT_SETTINGS = {
    'font_size': 16,
    # Common image formats that are supported in PySide6.
    'image_list_file_formats': 'bmp, gif, jpg, jpeg, png, tif, tiff, webp',
    'image_list_image_width': 200,
    'tag_separator': ',',
    'insert_space_after_tag_separator': True,
    'autocomplete_tags': True,
    # dataset_only | dataset_and_vocab | off
    'autocomplete_mode': 'dataset_and_vocab',
    'models_directory_path': '',
    'caption_profile': 'SDXL (general)',
    'image_list_view_mode': 'list',  # list, grid, or a fixed column layout
    'trigger_token': '',
}


def get_settings() -> QSettings:
    # The test suite points this at a scratch file. Without it the tests
    # would clear the real settings, which Qt's test mode does not redirect
    # on Windows, where they live in the registry.
    settings_path = os.environ.get('TAGGUI_SETTINGS_PATH')
    if settings_path:
        return QSettings(settings_path, QSettings.Format.IniFormat)
    settings = QSettings('taggui', 'taggui')
    return settings


def get_tag_separator() -> str:
    settings = get_settings()
    tag_separator = settings.value(
        'tag_separator', defaultValue=DEFAULT_SETTINGS['tag_separator'],
        type=str)
    insert_space_after_tag_separator = settings.value(
        'insert_space_after_tag_separator',
        defaultValue=DEFAULT_SETTINGS['insert_space_after_tag_separator'],
        type=bool)
    if insert_space_after_tag_separator:
        tag_separator += ' '
    return tag_separator


def get_image_suffixes() -> list[str]:
    formats = get_settings().value(
        'image_list_file_formats',
        defaultValue=DEFAULT_SETTINGS['image_list_file_formats'], type=str)
    suffixes = []
    for suffix in formats.split(','):
        suffix = suffix.strip().lower()
        suffixes.append(suffix if suffix.startswith('.') else '.' + suffix)
    return suffixes
