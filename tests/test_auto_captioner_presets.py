import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace

import pytest

from auto_captioning.captioning_thread import add_caption_to_tags
from utils import caption_presets
from utils.caption_presets import (CAPTION_PRESETS, KREA_MODEL_ID,
                                   apply_caption_preset, build_character_prompt)
from utils.enums import CaptionDevice, CaptionPosition
from widgets.auto_captioner import CaptionSettingsForm


@pytest.fixture
def caption_form(monkeypatch):
    bitsandbytes = ModuleType('bitsandbytes')
    bitsandbytes.__spec__ = ModuleSpec('bitsandbytes', None)
    monkeypatch.setitem(sys.modules, 'bitsandbytes', bitsandbytes)
    return CaptionSettingsForm()


@pytest.mark.parametrize('preset_name', CAPTION_PRESETS)
def test_selecting_preset_fills_settings(caption_form, preset_name):
    form = caption_form
    assert form.preset_combo_box.itemText(0) == 'Custom'
    form.device_combo_box.setCurrentText(CaptionDevice.CPU)
    form.gpu_index_spin_box.setValue(2)
    form.trigger_line_edit.setText('previous')
    form.glasses_mode_combo_box.setCurrentText('Omit')
    form.caption_start_line_edit.setText('previous prefix')
    form.forced_words_line_edit.setText('previous words')
    form.load_in_4_bit_check_box.setChecked(True)
    form.min_new_token_count_spin_box.setValue(80)
    form.max_new_token_count_spin_box.setValue(90)
    form.use_sampling_check_box.setChecked(True)

    expected = apply_caption_preset(form.get_caption_settings(), preset_name)
    form.preset_combo_box.setCurrentText(preset_name)

    settings = form.get_caption_settings()
    assert settings == expected
    assert settings['model_id'] == KREA_MODEL_ID
    assert settings['glasses_mode'] == 'describe'
    assert settings['generation_parameters']['min_new_tokens'] == 0
    assert form.max_new_token_count_spin_box.minimum() == 1


def test_hair_mode_updates_prompt_and_preserves_other_edits(caption_form):
    form = caption_form
    describe, omit, hairstyle = CAPTION_PRESETS
    form.preset_combo_box.setCurrentText(describe)
    form.trigger_line_edit.setText('krea01')
    form.hair_mode_combo_box.setCurrentText('Omit')
    settings = form.get_caption_settings()
    assert settings['prompt'] == CAPTION_PRESETS[omit]['prompt']
    assert settings['hair_mode'] == 'omit'
    assert settings['trigger'] == 'krea01'

    form.hair_mode_combo_box.setCurrentText('Hairstyle only')
    assert form.get_caption_settings()['prompt'] == CAPTION_PRESETS[hairstyle]['prompt']
    form.prompt_text_edit.setPlainText('A hand-edited prompt.')
    form.leak_cleanup_check_box.setChecked(False)
    form.settings.sync()
    reopened = CaptionSettingsForm()
    assert reopened.preset_combo_box.currentText() == describe
    assert reopened.get_caption_settings() == form.get_caption_settings()


def test_custom_does_not_apply_a_preset(caption_form):
    form = caption_form
    settings = form.get_caption_settings()
    assert settings['trigger'] == ''
    assert settings['hair_mode'] == 'describe'
    assert settings['glasses_mode'] == 'describe'
    assert settings['leak_cleanup'] is False
    form.preset_combo_box.setCurrentText(next(iter(CAPTION_PRESETS)))
    settings = form.get_caption_settings()
    form.preset_combo_box.setCurrentText('Custom')
    assert form.get_caption_settings() == settings
    form.hair_mode_combo_box.setCurrentText('Omit')
    assert form.get_caption_settings()['prompt'] == settings['prompt']


def test_glasses_mode_rebuilds_prompt_and_persists(caption_form):
    form = caption_form
    form.preset_combo_box.setCurrentText('Krea Character - Hairstyle Only')
    form.glasses_mode_combo_box.setCurrentText('Omit')
    settings = form.get_caption_settings()
    assert settings['glasses_mode'] == 'omit'
    assert settings['prompt'] == build_character_prompt('hairstyle', 'omit')

    form.hair_mode_combo_box.setCurrentText('Omit')
    settings = form.get_caption_settings()
    assert settings['prompt'] == build_character_prompt('omit', 'omit')
    form.settings.sync()
    assert form.settings.value('preset_glasses_mode') == 'Omit'
    reopened = CaptionSettingsForm()
    assert reopened.get_caption_settings() == settings
    reopened.glasses_mode_combo_box.setCurrentText('Describe')
    assert reopened.get_caption_settings()['prompt'] == build_character_prompt('omit', 'describe')


@pytest.fixture
def generate_caption():
    pytest.importorskip('torch')
    from auto_captioning.auto_captioning_model import AutoCaptioningModel

    def generate(text, **overrides):
        settings = apply_caption_preset(
            {'device': CaptionDevice.CPU}, next(iter(CAPTION_PRESETS)))
        for key in ('trigger', 'hair_mode', 'glasses_mode', 'leak_cleanup'):
            settings.pop(key)
        settings.update(overrides)
        thread = SimpleNamespace(parent=lambda: None, tag_separator=', ')
        model = AutoCaptioningModel(thread, settings)
        model.model = SimpleNamespace(generate=lambda **kwargs: None)
        model.processor = SimpleNamespace(
            batch_decode=lambda *args, **kwargs: [text], tokenizer=object())
        return model.generate_caption({}, '')

    return generate


@pytest.mark.parametrize(('text', 'caption_start'), [
    ('The subject walks.', ''),
    ('krea01, The subject walks.', ''),
    ('The subject walks.', 'krea01'),
    ('krea01, The subject walks.', 'krea01,'),
    ('assistant: krea01, The subject walks.', ''),
])
def test_generated_caption_has_one_trigger(generate_caption, text, caption_start):
    caption, log = generate_caption(text, trigger=' krea01 ',
                                    caption_start=caption_start)
    assert caption == log == 'krea01, The subject walks.'


def test_legacy_caption_start_with_optional_keys_absent(generate_caption):
    caption, log = generate_caption('The subject walks.', caption_start='Wide shot.')
    assert caption == log == 'Wide shot. The subject walks.'


@pytest.fixture
def identity_cleanup(monkeypatch):
    identity_sentence = 'The subject has blue eyes.'
    lds = SimpleNamespace(
        normalize_appearance=lambda appearance: appearance,
        caption_has_identity_leak=lambda text, appearance: identity_sentence in text,
        drop_identity_sentences=lambda text, appearance: (
            text.replace(identity_sentence, '').strip()))
    monkeypatch.setattr(caption_presets, '_load_lds', lambda root: (lds, None))
    return identity_sentence


def test_generated_caption_cleans_leaks_with_blank_trigger(generate_caption,
                                                          identity_cleanup):
    caption, log = generate_caption(f'{identity_cleanup} The subject walks.',
                                    trigger=' ', leak_cleanup=True, hair_mode='omit')
    assert caption == 'The subject walks.'
    assert log == caption + '\nIdentity leak detected. Cleanup changed the caption.'


@pytest.mark.parametrize('glasses_mode', ['describe', 'omit'])
def test_generated_caption_passes_glasses_mode_to_cleanup(generate_caption, monkeypatch,
                                                         glasses_mode):
    eyewear = 'The subject wears glasses.'
    scene = 'The subject sits at a desk.'

    def has_leak(text, appearance):
        return appearance['glasses'] == 'omit' and eyewear in text

    lds = SimpleNamespace(
        normalize_appearance=lambda appearance: appearance,
        caption_has_identity_leak=has_leak,
        drop_identity_sentences=lambda text, appearance: text.replace(eyewear, '').strip())
    monkeypatch.setattr(caption_presets, '_load_lds', lambda root: (lds, None))
    text = f'{eyewear} {scene}'
    caption, _ = generate_caption(text, leak_cleanup=True, glasses_mode=glasses_mode)
    assert caption == (scene if glasses_mode == 'omit' else text)


def test_empty_cleanup_warns_and_preserves_tags(generate_caption,
                                               identity_cleanup):
    caption, log = generate_caption(identity_cleanup, leak_cleanup=True,
                                    trigger='krea01')
    assert caption == ''
    assert 'Warning: Identity cleanup removed the entire caption.' in log
    assert add_caption_to_tags(
        ['existing'], caption, CaptionPosition.OVERWRITE_ALL_TAGS) == ['existing']
