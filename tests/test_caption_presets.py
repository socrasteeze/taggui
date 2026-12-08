import warnings
from pathlib import Path

import pytest

from utils.caption_presets import (CAPTION_PRESETS, DEFAULT_LDS_ROOT,
                                   apply_caption_preset, build_character_prompt,
                                   postprocess_caption)
from utils.enums import CaptionPosition


@pytest.fixture
def lds_root():
    service = DEFAULT_LDS_ROOT / 'backend' / 'app' / 'services' / 'face_variations.py'
    if not service.is_file():
        pytest.skip('LDS checkout unavailable for the cleanup integration tests')
    return DEFAULT_LDS_ROOT


def test_apply_named_presets():
    names = {
        'Krea Character - Hair Describe': 'describe',
        'Krea Character - Hair Omit': 'omit',
        'Krea Character - Hairstyle Only': 'hairstyle',
    }
    assert set(CAPTION_PRESETS) == set(names)
    original = {'device': 'GPU if available', 'gpu_index': 1, 'forced_words': 'test',
                'generation_parameters': {'min_new_tokens': 200, 'num_beams': 4}}
    for name, hair_mode in names.items():
        settings = apply_caption_preset(original, name)
        assert settings['gpu_index'] == 1
        assert settings['forced_words'] == ''
        assert settings['generation_parameters']['num_beams'] == 1
        assert settings['generation_parameters']['min_new_tokens'] == 0
        assert settings['caption_position'] == CaptionPosition.OVERWRITE_ALL_TAGS
        assert settings['trigger'] == ''
        assert settings['leak_cleanup'] is True
        assert settings['hair_mode'] == hair_mode
        assert settings['glasses_mode'] == 'describe'
    assert original['generation_parameters']['min_new_tokens'] == 200


@pytest.mark.parametrize(('trigger', 'prefix'), [('', ''), ('  ', ''), (' krea01 ', 'krea01, ')])
def test_trigger(trigger, prefix):
    text = 'The subject looks toward the camera.'
    caption, info = postprocess_caption(text, trigger, 'omit', False)
    assert caption == prefix + text
    assert info['warning'] is None


@pytest.mark.parametrize('wrapper', [
    'assistant {caption}',
    'user\nDescribe the image.\nassistant\n{caption}',
    '<|im_start|>user\nDescribe the image.<|im_end|>\n<|im_start|>assistant\n{caption}<|im_end|>',
    '<|user|>Describe the image.<|assistant|>{caption}',
])
def test_strip_chat_template(wrapper):
    text = 'The subject looks toward the camera.'
    caption, _ = postprocess_caption(wrapper.format(caption=text), '', 'omit', False)
    assert caption == text


def test_leak_cleanup_omit(lds_root):
    text = 'The subject has long blonde hair and blue eyes. She walks toward the camera.'
    caption, info = postprocess_caption(text, '', 'omit', True, lds_root)
    assert caption == 'She walks toward the camera.'
    assert info == dict(leak_detected=True, cleaned=True, still_leaking=False, warning=None)


def test_leak_cleanup_describe(lds_root):
    text = 'The subject has long blonde hair. The subject has blue eyes. The subject walks away.'
    caption, info = postprocess_caption(text, '', 'describe', True, lds_root)
    assert caption == 'The subject has long blonde hair. The subject walks away.'
    assert info['leak_detected'] is True
    assert info['still_leaking'] is False


def test_hairstyle_cleanup_keeps_other_colours_and_sentences(lds_root):
    text = ('A full-body shot shows the subject in a courtyard. The subject wears a purple jacket. '
            'The subject has long blonde hair. Soft sunlight falls across the wall.')
    caption, info = postprocess_caption(text, '', 'hairstyle', True, lds_root)
    assert caption == text.replace('long blonde hair', 'long hair')
    assert info == dict(leak_detected=True, cleaned=True, still_leaking=False, warning=None)


def test_all_appearance_prompts_are_distinct():
    hair_rules = {
        'describe': 'Include its colour, length, style',
        'omit': 'Leave out hairstyle, hair colour, length, texture',
        'hairstyle': 'Leave out hair colour.',
    }
    glasses_rules = {
        'describe': 'State whether the subject wears glasses or sunglasses.',
        'omit': 'Do not mention glasses, sunglasses, or spectacles, including whether they are worn.',
    }
    prompts = set()
    for hair_mode, hair_rule in hair_rules.items():
        for glasses_mode, glasses_rule in glasses_rules.items():
            prompt = build_character_prompt(hair_mode, glasses_mode)
            assert hair_rule in prompt
            assert glasses_rule in prompt
            assert ('(except glasses and sunglasses)' in prompt) == (glasses_mode == 'omit')
            prompts.add(prompt)
    assert len(prompts) == 6


@pytest.mark.parametrize(('hair_mode', 'expected_hair'), [
    ('describe', 'The subject has long blonde hair.'),
    ('omit', ''),
    ('hairstyle', 'The subject has long hair.'),
])
@pytest.mark.parametrize('glasses_mode', ['describe', 'omit'])
def test_glasses_cleanup_with_each_hair_mode(lds_root, hair_mode, expected_hair,
                                            glasses_mode):
    hair = 'The subject has long blonde hair.'
    glasses = ('The subject wears round black glasses and sits at a desk.',
               'She looks at the viewer through thin-rimmed glasses.',
               'Her blue eyes look through thin-rimmed glasses.',
               'The subject is not wearing sunglasses.')
    scene = 'A lamp lights the room.'
    text = ' '.join((hair, *glasses, scene))
    caption, info = postprocess_caption(text, '', hair_mode, True, lds_root,
                                        glasses_mode=glasses_mode)
    expected_glasses = ()
    if glasses_mode == 'describe':
        expected_glasses = (*glasses[:2], glasses[2].replace('blue ', ''), glasses[3])
    assert caption == ' '.join(filter(None, (expected_hair, *expected_glasses, scene)))
    assert info == dict(leak_detected=True, cleaned=True, still_leaking=False, warning=None)


def test_default_describe_does_not_flag_glasses(lds_root):
    text = 'The subject wears silver spectacles.'
    caption, info = postprocess_caption(text, '', 'describe', True, lds_root)
    assert caption == text
    assert info == dict(leak_detected=False, cleaned=False, still_leaking=False, warning=None)


@pytest.mark.parametrize(('wearing', 'expected'), [
    ('is not wearing', 'Not wearing black glasses.'),
    ("isn't wearing", "Isn't wearing black glasses."),
    ('wears', 'Wears black glasses.'),
])
def test_describe_preserves_glasses_when_lds_cannot_clean_face_shape(lds_root, wearing,
                                                                    expected):
    text = f'The subject has a round face and {wearing} black glasses.'
    caption, info = postprocess_caption(text, '', 'describe', True, lds_root)
    assert caption == expected
    assert info == dict(leak_detected=True, cleaned=True, still_leaking=False, warning=None)


def test_empty_caption_has_warning(lds_root):
    caption, info = postprocess_caption('The subject has blue eyes.', 'krea01', 'omit', True, lds_root)
    assert caption == ''
    assert info['leak_detected'] is True
    assert info['warning'] == 'Identity cleanup removed the entire caption.'


def test_missing_lds_warns_once_and_keeps_caption():
    lds_root = Path(__file__).parent / 'missing-lds-checkout'
    text = 'The subject has long blonde hair.'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        first = postprocess_caption(text, '', 'omit', True, lds_root)
        second = postprocess_caption(text, '', 'omit', True, lds_root)
    assert len(caught) == 1
    assert first == second
    assert first[0] == text
    assert first[1]['leak_detected'] is None
    assert 'Identity cleanup skipped' in first[1]['warning']
