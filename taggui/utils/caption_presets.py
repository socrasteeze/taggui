"""Krea character caption settings and optional LDS cleanup, without Qt."""

import importlib.util
import re
from functools import lru_cache
from pathlib import Path
from warnings import warn

from utils.enums import CaptionPosition


DEFAULT_LDS_ROOT = Path(r'D:\lora-dataset-studio')
KREA_MODEL_ID = 'huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated'

_HAIR_GUIDANCE = {
    'describe': ('Use a separate sentence for visible hair. Include its colour, '
                 'length, style, and how it falls when visible.'),
    'omit': ('Leave out hairstyle, hair colour, length, texture, and how hair '
             'falls. Include visible hair accessories.'),
    'hairstyle': ('Use a separate sentence for visible hair. Describe its length, '
                  'style, and how it falls. Leave out hair colour.'),
}
_GLASSES_GUIDANCE = {
    'describe': ('State whether the subject wears glasses or sunglasses. '
                 'Describe any visible eyewear as an accessory.'),
    'omit': ('Do not mention glasses, sunglasses, or spectacles, including '
             'whether they are worn.'),
}


def build_character_prompt(hair_mode: str, glasses_mode: str = 'describe') -> str:
    # Follow LDS Straightforward framing and the Krea hair policy. TagGUI
    # always requests "the subject" and a full image-caption paragraph.
    accessories = 'clothing and accessories with their colours'
    if glasses_mode == 'omit':
        accessories += ' (except glasses and sunglasses)'
    return (
        'Caption Type: Straightforward.\n\n'
        'Write one paragraph of natural prose (60 to 120 words) about this image. '
        'Begin with the shot framing and camera angle, then describe the pose or '
        f'action, expression and gaze, {accessories}, '
        'setting, lighting, and mood. Describe only what is visible. Refer to '
        'the person as "the subject". Use only gender-neutral pronouns (they, '
        'them, their). Never use she, her, he, or his. Use actions and states '
        'for expression and gaze, such as smiling or looking at the camera. Leave out names, '
        'age, gender, ethnicity, eye colour, skin tone, face shape, and facial '
        f'features. {_HAIR_GUIDANCE[hair_mode]} {_GLASSES_GUIDANCE[glasses_mode]} '
        'Output only the caption. Use complete sentences, with no preamble, '
        'trigger word, or tag list.'
    )


def _character_preset(hair_mode: str, glasses_mode: str = 'describe') -> dict:
    return {
        'model_id': KREA_MODEL_ID,
        'prompt': build_character_prompt(hair_mode, glasses_mode),
        'generation_parameters': {
            'min_new_tokens': 0,
            'max_new_tokens': 180,
            'num_beams': 1,
            'length_penalty': 1.0,
            'do_sample': False,
            'temperature': 1.0,
            'top_k': 50,
            'top_p': 1.0,
            'repetition_penalty': 1.0,
            'no_repeat_ngram_size': 0,
        },
        'caption_start': '',
        'caption_position': CaptionPosition.OVERWRITE_ALL_TAGS.value,
        'remove_tag_separators': False,
        'load_in_4_bit': False,
        'trigger': '',
        'leak_cleanup': True,
        'hair_mode': hair_mode,
        'glasses_mode': glasses_mode,
    }


CAPTION_PRESETS = {
    'Krea Character - Hair Describe': _character_preset('describe'),
    'Krea Character - Hair Omit': _character_preset('omit'),
    'Krea Character - Hairstyle Only': _character_preset('hairstyle'),
}


def apply_caption_preset(caption_settings: dict, preset_name: str) -> dict:
    """Return updated settings while preserving the caller's device and other options."""
    preset = CAPTION_PRESETS[preset_name]
    return {
        **caption_settings,
        **preset,
        'bad_words': '',
        'forced_words': '',
        'joycaption_tag_grounding': False,
        'generation_parameters': {
            **caption_settings.get('generation_parameters', {}),
            **preset['generation_parameters'],
        },
    }


@lru_cache(maxsize=None)
def _load_lds(root: Path):
    path = root / 'backend' / 'app' / 'services' / 'face_variations.py'
    try:
        spec = importlib.util.spec_from_file_location('lds_face_variations', path)
        module = importlib.util.module_from_spec(spec)
        # Read and execute source directly to avoid creating bytecode in LDS.
        source = spec.loader.get_source(spec.name)
        exec(compile(source, str(path), 'exec', dont_inherit=True), module.__dict__)
        for name in ('normalize_appearance', 'caption_has_identity_leak',
                     'drop_identity_sentences'):
            if not callable(getattr(module, name, None)):
                raise ImportError(f'LDS is missing {name}')
    except Exception as error:
        warning = f'LDS unavailable at {root} ({error}). Identity cleanup skipped.'
        warn(warning, RuntimeWarning, stacklevel=2)
        return None, warning
    return module, None


_CHAT_TOKEN = re.compile(r'<\|([^<>|]+)\|>')
_ASSISTANT_HEADER = re.compile(r'(?im)^[ \t]*assistant[ \t]*(?::[ \t]*|\r?\n|$)')
_LEADING_ROLE = re.compile(r'(?i)^(?:(?:assistant|user|system)\b[\s:]*)+')
_SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])\s+')
_GLASSES = r'\b(?:eyeglasses|glasses|sunglasses|spectacles)\b(?!\s+of\b)'


def _strip_chat_template(text: str) -> str:
    def replace_token(match: re.Match) -> str:
        role = match[1]
        return f'\n{role}\n' if role in ('assistant', 'user', 'system') else '\n'

    text = _CHAT_TOKEN.sub(replace_token, text)
    caption_start = 0
    for match in _ASSISTANT_HEADER.finditer(text):
        caption_start = match.end()
    return _LEADING_ROLE.sub('', text[caption_start:].strip()).strip()


# Older LDS has no colour-only policy. Restrict this fallback to colour
# adjectives directly before a hair term, leaving clothing colours alone.
_LEGACY_HAIR_COLOUR = re.compile(
    r'\b(?:(?:light|dark) )?(?:blond[e]?|brunette|auburn|black|brown|red|'
    r'ginger|grey|gray|white|silver|pink|purple|blue|green|orange|golden) '
    r'(?=(?:hair|ponytail|braid|bun|bangs|curls|pigtails)\b(?! (?:clips?|ties?|'
    r'bands?|ribbons?|bows?|pins?|accessories)\b))', re.I)


def _preserve_glasses_sentence(sentence: str, lds, appearance: dict,
                               krea_appearance: dict | None) -> str:
    if not lds.caption_has_identity_leak(sentence, appearance=appearance):
        return sentence
    eyewear = getattr(lds, '_KREA_GLASSES', _GLASSES)
    phrase = re.search(
        rf'\b(?:(?:(?:does|do|did|is|are|was|were)n[\x27’]t\s+|'
        rf'(?:does|do|did)\s+not\s+|(?:never|not)\s+)?wear(?:s|ing)?\s+|'
        rf'(?:without|with|no)\s+)?(?:(?:any|a pair of|the)\s+)?(?:{eyewear})',
        sentence, re.I)
    if not phrase:
        return sentence
    # LDS drops the whole sentence for locked traits, even when glasses are Describe.
    cleaner = getattr(lds, 'clean_krea_character_caption', None)
    if callable(cleaner):
        cleaned = cleaner(sentence, appearance=krea_appearance)
        if (re.search(eyewear, cleaned, re.I)
                and not lds.caption_has_identity_leak(cleaned, appearance=appearance)):
            return cleaned
    # If LDS cannot remove the other trait in place, retain the eyewear phrase.
    detail = phrase[0]
    return detail[0].upper() + detail[1:] + '.'


def _clean_identity(caption: str, lds, hair_mode: str,
                    glasses_mode: str) -> tuple[str, bool, bool]:
    hair_state = 'describe' if hair_mode == 'hairstyle' else hair_mode
    appearance = lds.normalize_appearance({'hair': hair_state, 'glasses': glasses_mode})
    # The sentence filter applies the glasses policy. LDS Krea needs an unset
    # policy to keep hairstyles while removing colour.
    krea_appearance = None if hair_mode == 'hairstyle' else appearance
    krea_check = getattr(lds, 'krea_has_identity_leak', None)
    krea_clean = getattr(lds, 'clean_krea_character_caption', None)

    def has_leak(text: str) -> bool:
        if lds.caption_has_identity_leak(text, appearance=appearance):
            return True
        if callable(krea_check) and callable(krea_clean):
            return krea_check(text, appearance=krea_appearance)
        return hair_mode == 'hairstyle' and bool(_LEGACY_HAIR_COLOUR.search(text))

    detected = has_leak(caption)
    if not detected:
        return caption, False, False

    if glasses_mode == 'describe':
        caption = ' '.join(
            _preserve_glasses_sentence(sentence, lds, appearance, krea_appearance)
            for sentence in _SENTENCE_BOUNDARY.split(caption))
    caption = lds.drop_identity_sentences(caption, appearance=appearance)
    if callable(krea_check) and callable(krea_clean):
        # The LDS Krea cleaner caps its output at two sentences per call.
        sentences = (
            (krea_clean(sentence, appearance=krea_appearance)
             if krea_check(sentence, appearance=krea_appearance) else sentence)
            for sentence in _SENTENCE_BOUNDARY.split(caption)
        )
        caption = ' '.join(filter(None, sentences))
    elif hair_mode == 'hairstyle':
        caption = _LEGACY_HAIR_COLOUR.sub('', caption)
    return caption, detected, has_leak(caption)


def postprocess_caption(text: str, trigger: str, hair_mode: str,
                        leak_cleanup: bool, lds_root: str | Path | None = None,
                        *, glasses_mode: str = 'describe'
                        ) -> tuple[str, dict]:
    """Return the caption and diagnostics for the caller's caption log.

    Leak flags are None when cleanup is disabled or LDS is unavailable.
    An empty result carries a warning and never contains only a trigger.
    """
    if hair_mode not in _HAIR_GUIDANCE:
        raise ValueError(f'Unknown hair mode: {hair_mode!r}')
    if glasses_mode not in _GLASSES_GUIDANCE:
        raise ValueError(f'Unknown glasses mode: {glasses_mode!r}')
    caption = _strip_chat_template(text)
    trigger = trigger.strip()
    if trigger:
        # A model or the legacy caption prefix may already supply the trigger.
        prefix = rf'^(?:{re.escape(trigger)}(?:\s*,\s*|\s+|$))+'
        caption = re.sub(prefix, '', caption, flags=re.IGNORECASE)
    info = dict(leak_detected=None, cleaned=False, still_leaking=None, warning=None)
    if leak_cleanup and caption:
        root = Path(lds_root) if lds_root is not None else DEFAULT_LDS_ROOT
        lds, info['warning'] = _load_lds(root.resolve())
        if lds is not None:
            original = caption
            caption, info['leak_detected'], info['still_leaking'] = _clean_identity(
                caption, lds, hair_mode, glasses_mode)
            info['cleaned'] = caption != original
    if not caption:
        info['warning'] = ('Identity cleanup removed the entire caption.'
                           if info['cleaned'] else 'The model returned an empty caption.')
        return '', info
    if info['still_leaking']:
        info['warning'] = 'LDS still detects an identity leak after cleanup.'
    return (f'{trigger}, {caption}' if trigger else caption), info
