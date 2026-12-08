import sys
from pathlib import Path

from PySide6.QtCore import QModelIndex, Qt, Signal, Slot
from PySide6.QtGui import QFontMetrics, QTextCursor
from PySide6.QtWidgets import (QAbstractScrollArea, QApplication, QDockWidget,
                               QFileDialog, QFormLayout, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QProgressBar, QScrollArea, QStyle, QVBoxLayout,
                               QWidget)

from auto_captioning.captioning_thread import (WD_DEFAULT_BATCH_SIZE,
                                               CaptioningThread)
from auto_captioning.models_list import (MODELS, is_group_separator,
                                         is_tagger_model_id)
from dialogs.caption_multiple_images_dialog import CaptionMultipleImagesDialog
from models.image_list_model import ImageListModel
from utils.big_widgets import TallPushButton
from utils.caption_presets import (CAPTION_PRESETS, apply_caption_preset,
                                   build_character_prompt)
from utils.enums import CaptionDevice, CaptionPosition
from utils.settings import DEFAULT_SETTINGS, get_settings, get_tag_separator
from utils.settings_widgets import (FocusedScrollSettingsComboBox,
                                    FocusedScrollSettingsDoubleSpinBox,
                                    FocusedScrollSettingsSpinBox,
                                    SettingsBigCheckBox, SettingsLineEdit,
                                    SettingsPlainTextEdit)
from utils.utils import pluralize
from widgets.image_list import ImageList


# First entry of the cross-check model list.
NO_CROSS_CHECK = 'None'
HAIR_MODES = {'Describe': 'describe', 'Omit': 'omit',
              'Hairstyle only': 'hairstyle'}


def set_text_edit_height(text_edit: QPlainTextEdit, line_count: int):
    """
    Set the height of a text edit to the height of a given number of lines.
    """
    # From https://stackoverflow.com/a/46997337.
    document = text_edit.document()
    font_metrics = QFontMetrics(document.defaultFont())
    margins = text_edit.contentsMargins()
    height = int(font_metrics.lineSpacing() * line_count
                 + margins.top() + margins.bottom()
                 + document.documentMargin() * 2
                 + text_edit.frameWidth() * 2)
    text_edit.setFixedHeight(height)


class HorizontalLine(QFrame):
    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.Shape.HLine)
        self.setFrameShadow(QFrame.Shadow.Raised)


class CaptionSettingsForm(QVBoxLayout):
    def __init__(self):
        super().__init__()
        self.settings = get_settings()
        try:
            import bitsandbytes
            self.is_bitsandbytes_available = True
        except RuntimeError:
            self.is_bitsandbytes_available = False
        basic_settings_form = QFormLayout()
        basic_settings_form.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows)
        basic_settings_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.preset_combo_box = FocusedScrollSettingsComboBox(
            key='caption_preset', default='Custom')
        self.preset_combo_box.addItems(['Custom', *CAPTION_PRESETS])
        self.preset_combo_box.setToolTip('Load editable caption settings.')
        self.model_combo_box = FocusedScrollSettingsComboBox(key='model_id')
        # `setEditable()` must be called before `addItems()` to preserve any
        # custom model that was set.
        self.model_combo_box.setEditable(True)
        local_model_paths = self.get_local_model_paths()
        self.model_combo_box.addItems(local_model_paths)
        self.model_combo_box.addItems(MODELS)
        self._disable_group_separators()
        self.prompt_text_edit = SettingsPlainTextEdit(key='prompt')
        set_text_edit_height(self.prompt_text_edit, 4)
        self.trigger_line_edit = SettingsLineEdit(key='preset_trigger')
        self.trigger_line_edit.setClearButtonEnabled(True)
        self.trigger_line_edit.setToolTip('Add a trigger before each caption.')
        self.hair_mode_combo_box = FocusedScrollSettingsComboBox(
            key='preset_hair_mode', default='Describe')
        self.hair_mode_combo_box.addItems(list(HAIR_MODES))
        self.hair_mode_combo_box.setToolTip(
            'Set the hair policy for cleanup and Krea prompts.')
        self.glasses_mode_combo_box = FocusedScrollSettingsComboBox(
            key='preset_glasses_mode', default='Describe')
        self.glasses_mode_combo_box.addItems(['Describe', 'Omit'])
        self.leak_cleanup_check_box = SettingsBigCheckBox(
            key='preset_leak_cleanup', default=False,
            text='Identity leak cleanup')
        self.leak_cleanup_check_box.setToolTip(
            'Remove identifying details from captions.')
        self.caption_start_line_edit = SettingsLineEdit(key='caption_start')
        self.caption_start_line_edit.setClearButtonEnabled(True)
        self.caption_position_combo_box = FocusedScrollSettingsComboBox(
            key='caption_position')
        self.caption_position_combo_box.addItems(list(CaptionPosition))
        self.device_combo_box = FocusedScrollSettingsComboBox(key='device')
        self.device_combo_box.addItems(list(CaptionDevice))
        self.load_in_4_bit_container = QWidget()
        load_in_4_bit_layout = QHBoxLayout()
        load_in_4_bit_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        load_in_4_bit_layout.setContentsMargins(0, 0, 0, 0)
        self.load_in_4_bit_check_box = SettingsBigCheckBox(
            key='load_in_4_bit', default=True)
        load_in_4_bit_layout.addWidget(QLabel('Load in 4-bit'))
        load_in_4_bit_layout.addWidget(self.load_in_4_bit_check_box)
        self.load_in_4_bit_container.setLayout(load_in_4_bit_layout)
        self.remove_tag_separators_container = QWidget()
        remove_tag_separators_layout = QHBoxLayout(
            self.remove_tag_separators_container)
        remove_tag_separators_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        remove_tag_separators_layout.setContentsMargins(0, 0, 0, 0)
        self.remove_tag_separators_check_box = SettingsBigCheckBox(
            key='remove_tag_separators', default=True)
        remove_tag_separators_label = QLabel(
            'Remove tag separators in caption')
        remove_tag_separators_layout.addWidget(remove_tag_separators_label)
        remove_tag_separators_layout.addWidget(
            self.remove_tag_separators_check_box)
        self.joycaption_grounding_container = QWidget()
        joycaption_grounding_layout = QHBoxLayout(
            self.joycaption_grounding_container)
        joycaption_grounding_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        joycaption_grounding_layout.setContentsMargins(0, 0, 0, 0)
        self.joycaption_tag_grounding_check_box = SettingsBigCheckBox(
            key='joycaption_tag_grounding', default=False)
        joycaption_grounding_layout.addWidget(
            QLabel('Ground JoyCaption on existing tags'))
        joycaption_grounding_layout.addWidget(
            self.joycaption_tag_grounding_check_box)
        basic_settings_form.addRow('Preset', self.preset_combo_box)
        basic_settings_form.addRow('Model', self.model_combo_box)
        self.prompt_label = QLabel('Prompt')
        basic_settings_form.addRow(self.prompt_label, self.prompt_text_edit)
        self.trigger_label = QLabel('Trigger word (optional)')
        basic_settings_form.addRow(self.trigger_label, self.trigger_line_edit)
        self.hair_mode_label = QLabel('Hair')
        self.glasses_mode_label = QLabel('Glasses')
        self.hair_mode_label.setBuddy(self.hair_mode_combo_box)
        self.glasses_mode_label.setBuddy(self.glasses_mode_combo_box)
        appearance_layout = QGridLayout()
        appearance_layout.addWidget(self.hair_mode_label, 0, 0)
        appearance_layout.addWidget(self.glasses_mode_label, 0, 1)
        appearance_layout.addWidget(self.hair_mode_combo_box, 1, 0)
        appearance_layout.addWidget(self.glasses_mode_combo_box, 1, 1)
        appearance_layout.setColumnStretch(0, 1)
        appearance_layout.setColumnStretch(1, 1)
        basic_settings_form.addRow(appearance_layout)
        basic_settings_form.addRow(self.leak_cleanup_check_box)
        self.caption_start_label = QLabel('Start caption with')
        basic_settings_form.addRow(self.caption_start_label,
                                   self.caption_start_line_edit)
        basic_settings_form.addRow('Caption position',
                                   self.caption_position_combo_box)
        self.device_label = QLabel('Device')
        basic_settings_form.addRow(self.device_label, self.device_combo_box)
        basic_settings_form.addRow(self.load_in_4_bit_container)
        basic_settings_form.addRow(self.remove_tag_separators_container)
        basic_settings_form.addRow(self.joycaption_grounding_container)

        self.wd_tagger_settings_form_container = QWidget()
        wd_tagger_settings_form = QFormLayout(
            self.wd_tagger_settings_form_container)
        wd_tagger_settings_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        wd_tagger_settings_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.show_probabilities_check_box = SettingsBigCheckBox(
            key='wd_tagger_show_probabilities', default=True)
        self.min_probability_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='wd_tagger_min_probability', default=0.4, minimum=0.01,
            maximum=1)
        self.min_probability_spin_box.setSingleStep(0.01)
        self.character_min_probability_spin_box = (
            FocusedScrollSettingsDoubleSpinBox(
                key='wd_tagger_character_min_probability', default=0.85,
                minimum=0.01, maximum=1))
        self.character_min_probability_spin_box.setSingleStep(0.01)
        self.character_min_probability_spin_box.setToolTip(
            'WD taggers: the minimum probability for character tags, which '
            'need a higher bar than general tags.')
        self.use_mcut_check_box = SettingsBigCheckBox(
            key='wd_tagger_use_mcut', default=False)
        self.use_mcut_check_box.setToolTip(
            'WD taggers: pick the general tag threshold for each image at the '
            'largest drop in probability, instead of using `Minimum '
            'probability`.')
        self.max_tags_spin_box = FocusedScrollSettingsSpinBox(
            key='wd_tagger_max_tags', default=30, minimum=1, maximum=999)
        self.batch_size_spin_box = FocusedScrollSettingsSpinBox(
            key='wd_tagger_batch_size', default=WD_DEFAULT_BATCH_SIZE,
            minimum=1, maximum=64)
        self.batch_size_spin_box.setToolTip(
            'Images sent to the tagger per inference call. Larger batches are '
            'faster but use more memory. Reduced automatically if the model '
            'only accepts one image at a time.')
        self.use_model_thresholds_check_box = SettingsBigCheckBox(
            key='tagger_use_model_thresholds', default=True)
        self.use_model_thresholds_check_box.setToolTip(
            "Use the per-category thresholds the model ships with, where it "
            "has them. Character tags need a much higher bar than general "
            "ones, so a single value across every category is a poor fit. "
            "Turn this off to apply `Minimum probability` to every category "
            "instead.")
        tags_to_exclude_form = QFormLayout()
        tags_to_exclude_form.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows)
        tags_to_exclude_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.cross_check_combo_box = FocusedScrollSettingsComboBox(
            key='wd_tagger_cross_check_model_id')
        self.cross_check_combo_box.addItems(
            [NO_CROSS_CHECK] + [model_id for model_id
                                in local_model_paths + MODELS
                                if is_tagger_model_id(model_id)])
        self.cross_check_combo_box.setToolTip(
            'Also run a second tagger and keep only the tags both of them '
            'return. Fewer wrong tags, at the cost of a slower run and some '
            'missed ones.')
        tags_to_exclude_form.addRow('Cross-check with',
                                    self.cross_check_combo_box)
        self.keep_list_line_edit = SettingsLineEdit(
            key='wd_tagger_keep_list_path')
        self.keep_list_line_edit.setClearButtonEnabled(True)
        self.keep_list_line_edit.setPlaceholderText(
            'Text file with one tag per line')
        self.keep_list_line_edit.setToolTip(
            'When set, only tags listed in this file are kept. Case and '
            'underscores are ignored.')
        browse_action = self.keep_list_line_edit.addAction(
            QApplication.style().standardIcon(
                QStyle.StandardPixmap.SP_DirOpenIcon),
            QLineEdit.ActionPosition.TrailingPosition)
        browse_action.setToolTip('Choose a file')
        browse_action.triggered.connect(self.choose_keep_list_file)
        tags_to_exclude_form.addRow('Tags to keep',
                                    self.keep_list_line_edit)
        self.flagged_list_line_edit = SettingsLineEdit(
            key='wd_tagger_flagged_list_path')
        self.flagged_list_line_edit.setClearButtonEnabled(True)
        self.flagged_list_line_edit.setPlaceholderText(
            'Text file with one tag per line')
        self.flagged_list_line_edit.setToolTip(
            'Tags listed in this file are never added to captions. When a '
            'review file is set, they are written to it instead.')
        tags_to_exclude_form.addRow('Flagged tags',
                                    self.flagged_list_line_edit)
        self.review_file_line_edit = SettingsLineEdit(
            key='wd_tagger_review_file_path')
        self.review_file_line_edit.setClearButtonEnabled(True)
        self.review_file_line_edit.setPlaceholderText('CSV file')
        self.review_file_line_edit.setToolTip(
            'When set, tags only one of the cross-checked taggers returned, '
            'and flagged tags, are appended to this file as: image, tag, '
            'tagger, probability, reason.')
        tags_to_exclude_form.addRow('Review file',
                                    self.review_file_line_edit)
        self.tags_to_exclude_text_edit = SettingsPlainTextEdit(
            key='wd_tagger_tags_to_exclude')
        tags_to_exclude_form.addRow('Tags to exclude',
                                    self.tags_to_exclude_text_edit)
        set_text_edit_height(self.tags_to_exclude_text_edit, 4)
        wd_tagger_settings_form.addRow('Show probabilities',
                                       self.show_probabilities_check_box)
        wd_tagger_settings_form.addRow('Minimum probability',
                                       self.min_probability_spin_box)
        wd_tagger_settings_form.addRow(
            'Minimum character probability',
            self.character_min_probability_spin_box)
        wd_tagger_settings_form.addRow('Use MCut threshold',
                                       self.use_mcut_check_box)
        wd_tagger_settings_form.addRow('Maximum tags', self.max_tags_spin_box)
        wd_tagger_settings_form.addRow('Batch size', self.batch_size_spin_box)
        wd_tagger_settings_form.addRow(
            "Use the model's thresholds", self.use_model_thresholds_check_box)
        wd_tagger_settings_form.addRow(tags_to_exclude_form)

        self.toggle_advanced_settings_form_button = TallPushButton(
            'Show Advanced Settings')

        self.advanced_settings_form_container = QWidget()
        advanced_settings_form = QFormLayout(
            self.advanced_settings_form_container)
        advanced_settings_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        advanced_settings_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        bad_forced_words_form = QFormLayout()
        bad_forced_words_form.setRowWrapPolicy(
            QFormLayout.RowWrapPolicy.WrapAllRows)
        bad_forced_words_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.bad_words_line_edit = SettingsLineEdit(key='bad_words')
        self.bad_words_line_edit.setClearButtonEnabled(True)
        self.forced_words_line_edit = SettingsLineEdit(key='forced_words')
        self.forced_words_line_edit.setClearButtonEnabled(True)
        bad_forced_words_form.addRow('Discourage from caption',
                                     self.bad_words_line_edit)
        bad_forced_words_form.addRow('Include in caption',
                                     self.forced_words_line_edit)
        self.min_new_token_count_spin_box = FocusedScrollSettingsSpinBox(
            key='min_new_tokens', default=1, minimum=0, maximum=999)
        self.max_new_token_count_spin_box = FocusedScrollSettingsSpinBox(
            key='max_new_tokens', default=100, minimum=1, maximum=999)
        self.beam_count_spin_box = FocusedScrollSettingsSpinBox(
            key='num_beams', default=1, minimum=1, maximum=99)
        self.length_penalty_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='length_penalty', default=1, minimum=-5, maximum=5)
        self.length_penalty_spin_box.setSingleStep(0.1)
        self.use_sampling_check_box = SettingsBigCheckBox(key='do_sample',
                                                          default=False)
        # The temperature must be positive.
        self.temperature_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='temperature', default=1, minimum=0.01, maximum=2)
        self.temperature_spin_box.setSingleStep(0.01)
        self.top_k_spin_box = FocusedScrollSettingsSpinBox(
            key='top_k', default=50, minimum=0, maximum=200)
        self.top_p_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='top_p', default=1, minimum=0, maximum=1)
        self.top_p_spin_box.setSingleStep(0.01)
        self.repetition_penalty_spin_box = FocusedScrollSettingsDoubleSpinBox(
            key='repetition_penalty', default=1, minimum=1, maximum=2)
        self.repetition_penalty_spin_box.setSingleStep(0.01)
        self.no_repeat_ngram_size_spin_box = FocusedScrollSettingsSpinBox(
            key='no_repeat_ngram_size', default=3, minimum=0, maximum=5)
        self.gpu_index_spin_box = FocusedScrollSettingsSpinBox(
            key='gpu_index', default=0, minimum=0, maximum=9)
        self.generation_parameter_spin_boxes = {
            'min_new_tokens': self.min_new_token_count_spin_box,
            'max_new_tokens': self.max_new_token_count_spin_box,
            'num_beams': self.beam_count_spin_box,
            'length_penalty': self.length_penalty_spin_box,
            'temperature': self.temperature_spin_box,
            'top_k': self.top_k_spin_box,
            'top_p': self.top_p_spin_box,
            'repetition_penalty': self.repetition_penalty_spin_box,
            'no_repeat_ngram_size': self.no_repeat_ngram_size_spin_box,
        }
        advanced_settings_form.addRow(bad_forced_words_form)
        advanced_settings_form.addRow(HorizontalLine())
        advanced_settings_form.addRow('Minimum tokens',
                                      self.min_new_token_count_spin_box)
        advanced_settings_form.addRow('Maximum tokens',
                                      self.max_new_token_count_spin_box)
        advanced_settings_form.addRow('Number of beams',
                                      self.beam_count_spin_box)
        advanced_settings_form.addRow('Length penalty',
                                      self.length_penalty_spin_box)
        advanced_settings_form.addRow('Use sampling',
                                      self.use_sampling_check_box)
        advanced_settings_form.addRow('Temperature',
                                      self.temperature_spin_box)
        advanced_settings_form.addRow('Top-k', self.top_k_spin_box)
        advanced_settings_form.addRow('Top-p', self.top_p_spin_box)
        advanced_settings_form.addRow('Repetition penalty',
                                      self.repetition_penalty_spin_box)
        advanced_settings_form.addRow('No repeat n-gram size',
                                      self.no_repeat_ngram_size_spin_box)
        advanced_settings_form.addRow(HorizontalLine())
        advanced_settings_form.addRow('GPU index', self.gpu_index_spin_box)
        self.advanced_settings_form_container.hide()

        self.addLayout(basic_settings_form)
        self.addWidget(self.wd_tagger_settings_form_container)
        self.horizontal_line = HorizontalLine()
        self.addWidget(self.horizontal_line)
        self.addWidget(self.toggle_advanced_settings_form_button)
        self.addWidget(self.advanced_settings_form_container)
        self.addStretch()

        self.model_combo_box.currentTextChanged.connect(
            self.show_settings_for_model)
        self.device_combo_box.currentTextChanged.connect(
            self.set_load_in_4_bit_visibility)
        self.toggle_advanced_settings_form_button.clicked.connect(
            self.toggle_advanced_settings_form)
        # Make sure the minimum new token count is less than or equal to the
        # maximum new token count.
        self.min_new_token_count_spin_box.valueChanged.connect(
            lambda count: self.max_new_token_count_spin_box.setMinimum(
                max(1, count)))
        self.max_new_token_count_spin_box.valueChanged.connect(
            self.min_new_token_count_spin_box.setMaximum)
        self.preset_combo_box.currentTextChanged.connect(self.apply_preset)
        self.hair_mode_combo_box.currentTextChanged.connect(
            self.update_preset_prompt)
        self.glasses_mode_combo_box.currentTextChanged.connect(
            self.update_preset_prompt)

        self.show_settings_for_model(self.model_combo_box.currentText())
        self.set_load_in_4_bit_visibility(self.device_combo_box.currentText())
        if not self.is_bitsandbytes_available:
            self.load_in_4_bit_check_box.setChecked(False)

    @Slot(str)
    def apply_preset(self, preset_name: str):
        if preset_name not in CAPTION_PRESETS:
            return
        preset = apply_caption_preset({}, preset_name)
        self.model_combo_box.setCurrentText(preset['model_id'])
        self.trigger_line_edit.setText(preset['trigger'])
        self.hair_mode_combo_box.setCurrentText(next(
            label for label, mode in HAIR_MODES.items()
            if mode == preset['hair_mode']))
        self.glasses_mode_combo_box.setCurrentText(preset['glasses_mode'].title())
        self.prompt_text_edit.setPlainText(preset['prompt'])
        self.leak_cleanup_check_box.setChecked(preset['leak_cleanup'])
        self.caption_start_line_edit.setText(preset['caption_start'])
        self.caption_position_combo_box.setCurrentText(
            preset['caption_position'])
        self.load_in_4_bit_check_box.setChecked(preset['load_in_4_bit'])
        self.remove_tag_separators_check_box.setChecked(
            preset['remove_tag_separators'])
        self.joycaption_tag_grounding_check_box.setChecked(
            preset['joycaption_tag_grounding'])
        self.bad_words_line_edit.setText(preset['bad_words'])
        self.forced_words_line_edit.setText(preset['forced_words'])
        generation_parameters = preset['generation_parameters']
        for name, spin_box in self.generation_parameter_spin_boxes.items():
            spin_box.setValue(generation_parameters[name])
        self.use_sampling_check_box.setChecked(
            generation_parameters['do_sample'])

    @Slot()
    def update_preset_prompt(self):
        if self.preset_combo_box.currentText() in CAPTION_PRESETS:
            self.prompt_text_edit.setPlainText(
                build_character_prompt(
                    HAIR_MODES[self.hair_mode_combo_box.currentText()],
                    self.glasses_mode_combo_box.currentText().lower()))

    @Slot()
    def choose_keep_list_file(self):
        path, _ = QFileDialog.getOpenFileName(
            caption='Select the tags to keep file',
            dir=self.keep_list_line_edit.text(),
            filter='Text files (*.txt);;All files (*)')
        if path:
            self.keep_list_line_edit.setText(path)

    def get_local_model_paths(self) -> list[str]:
        models_directory_path = self.settings.value(
            'models_directory_path',
            defaultValue=DEFAULT_SETTINGS['models_directory_path'], type=str)
        if not models_directory_path:
            return []
        models_directory_path = Path(models_directory_path)
        print(f'Loading local auto-captioning model paths under '
              f'{models_directory_path}...')
        # Auto-captioning models have a `config.json` file.
        config_paths = set(models_directory_path.glob('**/config.json'))
        # WD Tagger models have a `selected_tags.csv` file.
        selected_tags_paths = set(
            models_directory_path.glob('**/selected_tags.csv'))
        model_directory_paths = [str(path.parent) for path
                                 in config_paths | selected_tags_paths]
        model_directory_paths.sort()
        print(f'Loaded {len(model_directory_paths)} model '
              f'{pluralize("path", len(model_directory_paths))}.')
        return model_directory_paths

    def _disable_group_separators(self):
        """Render the roster's group labels as unselectable headings."""
        model = self.model_combo_box.model()
        if not hasattr(model, 'item'):
            return
        for row in range(self.model_combo_box.count()):
            if not is_group_separator(self.model_combo_box.itemText(row)):
                continue
            item = model.item(row)
            if item is not None:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable
                              & ~Qt.ItemFlag.ItemIsEnabled)

    @Slot(str)
    def show_settings_for_model(self, model_id: str):
        wd_tagger_widgets = [self.wd_tagger_settings_form_container]
        non_wd_tagger_widgets = [
            self.prompt_label,
            self.prompt_text_edit,
            self.trigger_label,
            self.trigger_line_edit,
            self.hair_mode_label,
            self.hair_mode_combo_box,
            self.glasses_mode_label,
            self.glasses_mode_combo_box,
            self.leak_cleanup_check_box,
            self.caption_start_label,
            self.caption_start_line_edit,
            self.device_label,
            self.device_combo_box,
            self.load_in_4_bit_container,
            self.remove_tag_separators_container,
            self.joycaption_grounding_container,
            self.horizontal_line,
            self.toggle_advanced_settings_form_button,
            self.advanced_settings_form_container
        ]
        is_wd_tagger_model = is_tagger_model_id(model_id)
        for widget in wd_tagger_widgets:
            widget.setVisible(is_wd_tagger_model)
        for widget in non_wd_tagger_widgets:
            widget.setVisible(not is_wd_tagger_model)
        is_joycaption = 'joycaption' in model_id.lower()
        self.joycaption_grounding_container.setVisible(
            (not is_wd_tagger_model) and is_joycaption)
        self.set_load_in_4_bit_visibility(self.device_combo_box.currentText())

    @Slot(str)
    def set_load_in_4_bit_visibility(self, device: str):
        model_id = self.model_combo_box.currentText()
        is_wd_tagger_model = is_tagger_model_id(model_id)
        if is_wd_tagger_model:
            self.load_in_4_bit_container.setVisible(False)
            return
        is_load_in_4_bit_available = (self.is_bitsandbytes_available
                                      and device == CaptionDevice.GPU)
        self.load_in_4_bit_container.setVisible(is_load_in_4_bit_available)

    @Slot()
    def toggle_advanced_settings_form(self):
        if self.advanced_settings_form_container.isHidden():
            self.advanced_settings_form_container.show()
            self.toggle_advanced_settings_form_button.setText(
                'Hide Advanced Settings')
        else:
            self.advanced_settings_form_container.hide()
            self.toggle_advanced_settings_form_button.setText(
                'Show Advanced Settings')

    def get_caption_settings(self) -> dict:
        return {
            'model_id': self.model_combo_box.currentText(),
            'prompt': self.prompt_text_edit.toPlainText(),
            'trigger': self.trigger_line_edit.text(),
            'hair_mode': HAIR_MODES[self.hair_mode_combo_box.currentText()],
            'glasses_mode': self.glasses_mode_combo_box.currentText().lower(),
            'leak_cleanup': self.leak_cleanup_check_box.isChecked(),
            'caption_start': self.caption_start_line_edit.text(),
            'caption_position': self.caption_position_combo_box.currentText(),
            'device': self.device_combo_box.currentText(),
            'gpu_index': self.gpu_index_spin_box.value(),
            'load_in_4_bit': self.load_in_4_bit_check_box.isChecked(),
            'remove_tag_separators':
                self.remove_tag_separators_check_box.isChecked(),
            'bad_words': self.bad_words_line_edit.text(),
            'forced_words': self.forced_words_line_edit.text(),
            'generation_parameters': {
                'do_sample': self.use_sampling_check_box.isChecked(),
                **{name: spin_box.value() for name, spin_box
                   in self.generation_parameter_spin_boxes.items()},
            },
            'wd_tagger_settings': {
                'show_probabilities':
                    self.show_probabilities_check_box.isChecked(),
                'min_probability': self.min_probability_spin_box.value(),
                'character_min_probability':
                    self.character_min_probability_spin_box.value(),
                'use_mcut': self.use_mcut_check_box.isChecked(),
                'max_tags': self.max_tags_spin_box.value(),
                'batch_size': self.batch_size_spin_box.value(),
                'use_model_thresholds':
                    self.use_model_thresholds_check_box.isChecked(),
                'tags_to_exclude':
                    self.tags_to_exclude_text_edit.toPlainText(),
                'cross_check_model_id':
                    '' if self.cross_check_combo_box.currentIndex() == 0
                    else self.cross_check_combo_box.currentText(),
                'keep_list_path': self.keep_list_line_edit.text(),
                'flagged_list_path': self.flagged_list_line_edit.text(),
                'review_file_path': self.review_file_line_edit.text()
            },
            'joycaption_tag_grounding':
                self.joycaption_tag_grounding_check_box.isChecked(),
        }


@Slot()
def restore_stdout_and_stderr():
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__


class AutoCaptioner(QDockWidget):
    caption_generated = Signal(QModelIndex, str, list)

    def __init__(self, image_list_model: ImageListModel,
                 image_list: ImageList):
        super().__init__()
        self.image_list_model = image_list_model
        self.image_list = image_list
        self.settings = get_settings()
        self.is_captioning = False
        self.captioning_thread = None
        self.processor = None
        self.model = None
        self.model_id: str | None = None
        self.model_device_type: str | None = None
        self.is_model_loaded_in_4_bit = None
        # Whether the last block of text in the console text edit should be
        # replaced with the next block of text that is outputted.
        self.replace_last_console_text_edit_block = False

        # Each `QDockWidget` needs a unique object name for saving its state.
        self.setObjectName('auto_captioner')
        self.setWindowTitle('Auto-Captioner')
        self.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea
                             | Qt.DockWidgetArea.RightDockWidgetArea)

        self.start_cancel_button = TallPushButton('Start Auto-Captioning')
        self.progress_bar = QProgressBar()
        self.progress_bar.setFormat('%v / %m images captioned (%p%)')
        self.progress_bar.hide()
        self.console_text_edit = QPlainTextEdit()
        set_text_edit_height(self.console_text_edit, 4)
        self.console_text_edit.setReadOnly(True)
        self.console_text_edit.hide()
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(self.start_cancel_button)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.console_text_edit)
        self.caption_settings_form = CaptionSettingsForm()
        layout.addLayout(self.caption_settings_form)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setSizeAdjustPolicy(
            QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setWidget(container)
        self.setWidget(scroll_area)

        self.start_cancel_button.clicked.connect(
            self.start_or_cancel_captioning)

    @Slot()
    def start_or_cancel_captioning(self):
        if self.is_captioning:
            # Cancel captioning.
            self.captioning_thread.is_canceled = True
            self.start_cancel_button.setEnabled(False)
            self.start_cancel_button.setText('Canceling Auto-Captioning...')
        else:
            # Start captioning.
            self.generate_captions()

    def set_is_captioning(self, is_captioning: bool):
        self.is_captioning = is_captioning
        button_text = ('Cancel Auto-Captioning' if is_captioning
                       else 'Start Auto-Captioning')
        self.start_cancel_button.setText(button_text)

    @Slot(str)
    def update_console_text_edit(self, text: str):
        # '\x1b[A' is the ANSI escape sequence for moving the cursor up.
        if text == '\x1b[A':
            self.replace_last_console_text_edit_block = True
            return
        text = text.strip()
        if not text:
            return
        if self.console_text_edit.isHidden():
            self.console_text_edit.show()
        if self.replace_last_console_text_edit_block:
            self.replace_last_console_text_edit_block = False
            # Select and remove the last block of text.
            self.console_text_edit.moveCursor(QTextCursor.MoveOperation.End)
            self.console_text_edit.moveCursor(
                QTextCursor.MoveOperation.StartOfBlock,
                QTextCursor.MoveMode.KeepAnchor)
            self.console_text_edit.textCursor().removeSelectedText()
            # Delete the newline.
            self.console_text_edit.textCursor().deletePreviousChar()
        self.console_text_edit.appendPlainText(text)

    @Slot()
    def show_alert(self):
        if self.captioning_thread.is_canceled:
            return
        if self.captioning_thread.is_error:
            icon = QMessageBox.Icon.Critical
            text = ('An error occurred during captioning. See the '
                    'Auto-Captioner console for more information.')
        else:
            icon = QMessageBox.Icon.Information
            text = 'Captioning has finished.'
        alert = QMessageBox()
        alert.setIcon(icon)
        alert.setText(text)
        alert.exec()

    @Slot()
    def generate_captions(self):
        selected_image_indices = self.image_list.get_selected_image_indices()
        selected_image_count = len(selected_image_indices)
        show_alert_when_finished = False
        if selected_image_count > 1:
            confirmation_dialog = CaptionMultipleImagesDialog(
                selected_image_count)
            reply = confirmation_dialog.exec()
            if reply != QMessageBox.StandardButton.Yes:
                return
            show_alert_when_finished = (confirmation_dialog
                                        .show_alert_check_box.isChecked())
        self.set_is_captioning(True)
        caption_settings = self.caption_settings_form.get_caption_settings()
        if caption_settings['caption_position'] != CaptionPosition.DO_NOT_ADD:
            self.image_list_model.add_to_undo_stack(
                action_name=f'Generate '
                            f'{pluralize("Caption", selected_image_count)}',
                should_ask_for_confirmation=selected_image_count > 1)
        if selected_image_count > 1:
            self.progress_bar.setRange(0, selected_image_count)
            self.progress_bar.setValue(0)
            self.progress_bar.show()
        tag_separator = get_tag_separator()
        models_directory_path = self.settings.value(
            'models_directory_path',
            defaultValue=DEFAULT_SETTINGS['models_directory_path'], type=str)
        models_directory_path = (Path(models_directory_path)
                                 if models_directory_path else None)
        self.captioning_thread = CaptioningThread(
            self, self.image_list_model, selected_image_indices,
            caption_settings, tag_separator, models_directory_path)
        self.captioning_thread.text_outputted.connect(
            self.update_console_text_edit)
        self.captioning_thread.clear_console_text_edit_requested.connect(
            self.console_text_edit.clear)
        self.captioning_thread.caption_generated.connect(
            self.caption_generated)
        self.captioning_thread.progress_bar_update_requested.connect(
            self.progress_bar.setValue)
        self.captioning_thread.finished.connect(
            lambda: self.set_is_captioning(False))
        self.captioning_thread.finished.connect(restore_stdout_and_stderr)
        self.captioning_thread.finished.connect(self.progress_bar.hide)
        self.captioning_thread.finished.connect(
            lambda: self.start_cancel_button.setEnabled(True))
        if show_alert_when_finished:
            self.captioning_thread.finished.connect(self.show_alert)
        # Redirect `stdout` and `stderr` so that the outputs are displayed in
        # the console text edit.
        sys.stdout = self.captioning_thread
        sys.stderr = self.captioning_thread
        self.captioning_thread.start()
