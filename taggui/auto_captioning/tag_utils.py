"""
Helpers shared by the ONNX taggers.

Kept out of `models/wd_tagger.py` so the tagger implementations can import them
without dragging in `AutoCaptioningModel`, and therefore torch. None of this
needs it.
"""
import re
from pathlib import Path

from utils.enums import CaptionPosition

# Tags that are punctuation faces rather than words, so their underscores are
# meaningful and must not be turned into spaces.
KAOMOJIS = ['0_0', '(o)_(o)', '+_+', '+_-', '._.', '<o>_<o>', '<|>_<|>', '=_=',
            '>_<', '3_3', '6_9', '>_o', '@_@', '^_^', 'o_o', 'u_u', 'x_x',
            '|_|', '||_||']


def get_onnx_providers(use_gpu: bool, gpu_index: int = 0) -> list:
    """
    Build the ONNX Runtime execution provider list, preferring GPU providers
    when the user selected the GPU and the corresponding provider is actually
    installed (e.g. onnxruntime-gpu or onnxruntime-directml). Falls back to CPU
    otherwise, so this is safe even with the CPU-only onnxruntime package.
    """
    # Imported here so the string helpers below stay usable from the image
    # list model without loading ONNX Runtime at startup.
    import onnxruntime

    available = onnxruntime.get_available_providers()
    providers = []
    if use_gpu:
        if 'CUDAExecutionProvider' in available:
            providers.append(('CUDAExecutionProvider',
                              {'device_id': gpu_index}))
        elif 'DmlExecutionProvider' in available:
            providers.append(('DmlExecutionProvider',
                              {'device_id': gpu_index}))
    providers.append('CPUExecutionProvider')
    return providers


def get_tags_to_exclude(tags_to_exclude_string: str) -> list[str]:
    if not tags_to_exclude_string.strip():
        return []
    tags = re.split(r'(?<!\\),', tags_to_exclude_string)
    tags = [tag.strip().replace(r'\,', ',') for tag in tags]
    return tags


def normalize_tag(tag: str) -> str:
    """Underscores become spaces, except in kaomoji tags."""
    if tag in KAOMOJIS:
        return tag
    return tag.replace('_', ' ')


def tag_key(tag: str, resolve=None) -> str:
    """
    The form two tags are compared in: case, underscores and repeated
    whitespace are ignored. `resolve` (e.g. `TagVocab.resolve`) additionally
    maps an alias to its canonical tag.
    """
    key = ' '.join(normalize_tag(tag.strip()).casefold().split())
    if resolve is None:
        return key
    canonical = resolve(key)
    if canonical == key:
        # Tag list CSVs usually spell names with underscores.
        canonical = resolve(key.replace(' ', '_'))
    return tag_key(canonical)


def dedupe_tags(tags: list[str], resolve=None) -> list[str]:
    """Drop tags equal under `tag_key` to an earlier one."""
    seen = set()
    unique_tags = []
    for tag in tags:
        key = tag_key(tag, resolve)
        if key not in seen:
            seen.add(key)
            unique_tags.append(tag)
    return unique_tags


def merge_caption(tags: list[str], caption: str,
                  position: CaptionPosition, separator: str) -> list[str]:
    if position == CaptionPosition.DO_NOT_ADD or not caption:
        return tags
    new_tags = caption.split(separator)
    if position in (CaptionPosition.BEFORE_FIRST_TAG,
                    CaptionPosition.AFTER_LAST_TAG):
        existing_keys = {tag_key(tag) for tag in tags}
        new_tags = [tag for tag in new_tags if tag_key(tag) not in existing_keys]
    if position == CaptionPosition.BEFORE_FIRST_TAG:
        return new_tags + tags
    if position == CaptionPosition.AFTER_LAST_TAG:
        return tags + new_tags
    if position == CaptionPosition.OVERWRITE_FIRST_TAG:
        return new_tags + tags[1:]
    if position == CaptionPosition.OVERWRITE_ALL_TAGS:
        return new_tags
    return tags.copy()


def read_keep_list(path: str) -> set[str] | None:
    """
    Tag keys from a keep-list file with one tag per line. `None` when no file
    is set, meaning every tag is kept.
    """
    if not path.strip():
        return None
    lines = Path(path.strip()).read_text(encoding='utf-8').splitlines()
    return {tag_key(line) for line in lines if line.strip()}


def mcut_threshold(probabilities) -> float:
    """
    Maximum Cut thresholding over a numpy array: the midpoint of the largest
    gap between consecutive probabilities sorted in descending order. Needs at
    least two probabilities.
    """
    # Array methods only, so this module still does not import numpy.
    sorted_probabilities = probabilities[probabilities.argsort()[::-1]]
    gaps = sorted_probabilities[:-1] - sorted_probabilities[1:]
    index = int(gaps.argmax())
    return (sorted_probabilities[index] + sorted_probabilities[index + 1]) / 2


def select_tags(result: tuple[tuple, tuple],
                other: tuple[tuple, tuple] | None = None,
                keep: set[str] | None = None,
                max_tags: int | None = None,
                flagged: set[str] | None = None) -> tuple[tuple, tuple]:
    """
    Narrow one tagger's `(tags, probabilities)` to the tags a second tagger
    (`other`) also returned, that are on the `keep` list and not on the
    `flagged` list, then cap the count. Order and probabilities stay those of
    the first tagger.
    """
    other_keys = (None if other is None
                  else {tag_key(tag) for tag in other[0]})
    pairs = [(tag, probability) for tag, probability in zip(*result)
             if (other_keys is None or tag_key(tag) in other_keys)
             and (keep is None or tag_key(tag) in keep)
             and (flagged is None or tag_key(tag) not in flagged)][:max_tags]
    if not pairs:
        return (), ()
    tags, probabilities = zip(*pairs)
    return tags, probabilities


def tags_for_review(result: tuple[tuple, tuple],
                    other: tuple[tuple, tuple] | None = None,
                    keep: set[str] | None = None,
                    flagged: set[str] | None = None,
                    tagger_names: tuple[str, str] = ('', '')) -> list[tuple]:
    """
    Tags `select_tags` leaves out of the caption that are worth a look, as
    `(tag, tagger name, probability, reason)` rows: every tag on the `flagged`
    list that either tagger returned (`flagged`, once per tag), and the tags
    on the `keep` list that only one of the two taggers returned
    (`disagreement`).
    """
    results = (result, ((), ()) if other is None else other)
    keys = [{tag_key(tag) for tag in tags} for tags, _ in results]
    rows = []
    for index, ((tags, probabilities), name) in enumerate(
            zip(results, tagger_names)):
        for tag, probability in zip(tags, probabilities):
            key = tag_key(tag)
            if flagged and key in flagged:
                if index == 0 or key not in keys[0]:
                    rows.append((tag, name, probability, 'flagged'))
            elif (other is not None and key not in keys[1 - index]
                  and (keep is None or key in keep)):
                rows.append((tag, name, probability, 'disagreement'))
    return rows
