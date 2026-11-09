"""
The application-wide style sheet, layered on the Fusion style.

Every colour comes from the palette, so it follows the light or dark colour
scheme without a second set of rules.
"""

STYLE_SHEET = '''
QLineEdit, QPlainTextEdit, QListView {
    border: 1px solid palette(mid);
    border-radius: 6px;
}
QLineEdit:focus, QPlainTextEdit:focus, QListView:focus {
    border-color: palette(highlight);
}
/* The text fields inside combo and spin boxes already sit in a frame. */
QComboBox QLineEdit, QAbstractSpinBox QLineEdit {
    border: none;
}
QListView {
    outline: 0;
}
QListView::item {
    border-radius: 6px;
}
QListView::item:hover:!selected {
    background: palette(midlight);
}
QListView::item:selected {
    background: palette(highlight);
    color: palette(highlighted-text);
}
QPushButton {
    border: 1px solid palette(mid);
    border-radius: 6px;
    padding: 5px 14px;
    background: palette(button);
}
QPushButton:hover, QPushButton:default {
    border-color: palette(highlight);
}
QPushButton:pressed {
    background: palette(midlight);
}
QPushButton:disabled {
    color: palette(mid);
}
QProgressBar {
    border: 1px solid palette(mid);
    border-radius: 6px;
    text-align: center;
}
QProgressBar::chunk {
    background: palette(highlight);
    border-radius: 5px;
}
QDockWidget::title {
    padding: 6px;
}
QToolTip {
    padding: 4px;
}
'''
