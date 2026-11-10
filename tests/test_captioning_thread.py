"""
Tests for the tagger path of `auto_captioning.captioning_thread`, with the
taggers faked: what matters here is which tags reach each image, not the
inference.
"""
import csv
from datetime import datetime

import pytest
from PIL import UnidentifiedImageError

from auto_captioning.captioning_thread import (CaptioningThread,
                                               add_caption_to_tags)
from models.image_list_model import ImageListModel
from utils.enums import CaptionPosition

WD_MODEL_ID = 'SmilingWolf/wd-eva02-large-tagger-v3'


class FakeTaggerModel:
    def __init__(self, results: dict):
        self.results = results
        self.max_tags_seen = []

    def generate_tags_batch(self, names, settings):
        self.max_tags_seen.append(settings['max_tags'])
        return [self.results[name] for name in names]


class FakeTagger:
    """Stands in for `WdTagger` / `PixaiTagger`; inputs are file names."""

    def __init__(self, results: dict):
        self.model = FakeTaggerModel(results)
        self.unfiltered_batches = 0

    def get_model_inputs(self, image_prompt, image):
        if image.path.name == 'broken.png':
            raise UnidentifiedImageError
        return image.path.name

    def _format_caption(self, tags, probabilities):
        caption = ', '.join(tags)
        return caption, caption

    def generate_captions_batch(self, names):
        self.unfiltered_batches += 1
        return [self._format_caption(*self.model.results[name])
                for name in names]


def tagger_settings(**overrides) -> dict:
    settings = {'show_probabilities': False, 'min_probability': 0.4,
                'max_tags': 30, 'batch_size': 8, 'use_model_thresholds': True,
                'tags_to_exclude': '', 'cross_check_model_id': '',
                'keep_list_path': ''}
    settings.update(overrides)
    return settings


@pytest.fixture
def run_tagger(make_image):
    def factory(names, tagger, cross_check_tagger=None, keep=None,
                flagged=None, **settings_overrides):
        model = ImageListModel(image_list_image_width=200, tag_separator=', ')
        model.beginResetModel()
        model.images = [make_image(name) for name in names]
        model.endResetModel()
        thread = CaptioningThread(
            None, model, [model.index(row) for row in range(len(names))],
            {'model_id': WD_MODEL_ID,
             'wd_tagger_settings': tagger_settings(**settings_overrides)},
            ', ', None)
        generated = {}
        thread.caption_generated.connect(
            lambda index, caption, tags: generated.update(
                {names[index.row()]: tags}))
        thread._run_wd_batched(tagger, CaptionPosition.OVERWRITE_ALL_TAGS,
                               True, datetime.now(), cross_check_tagger, keep,
                               flagged)
        return generated
    return factory


RESULTS = {'a.png': (('standing', 'from side', 'smile', 'long hair'),
                     (0.9, 0.8, 0.7, 0.6))}


def test_without_filters_the_tagger_formats_its_own_batch(run_tagger):
    tagger = FakeTagger(RESULTS)
    generated = run_tagger(['a.png'], tagger)
    assert generated == {'a.png': ['standing', 'from side', 'smile',
                                   'long hair']}
    assert tagger.unfiltered_batches == 1


def test_cross_checking_keeps_only_the_agreed_tags(run_tagger):
    tagger = FakeTagger(RESULTS)
    other = FakeTagger({'a.png': (('Long_Hair', 'from side'), (0.9, 0.9))})
    generated = run_tagger(['a.png'], tagger, other)
    assert generated == {'a.png': ['from side', 'long hair']}


def test_the_tag_limit_is_applied_after_cross_checking(run_tagger):
    """Capping each tagger first would drop tags before they are compared."""
    tagger = FakeTagger(RESULTS)
    other = FakeTagger({'a.png': (('smile', 'long hair'), (0.9, 0.9))})
    generated = run_tagger(['a.png'], tagger, other, max_tags=1)
    assert generated == {'a.png': ['smile']}
    assert tagger.model.max_tags_seen[0] > 30
    assert other.model.max_tags_seen[0] > 30


def test_the_keep_list_narrows_a_single_tagger(run_tagger):
    generated = run_tagger(['a.png'], FakeTagger(RESULTS),
                           keep={'standing', 'from side'})
    assert generated == {'a.png': ['standing', 'from side']}


def test_an_unreadable_image_is_skipped_and_the_rest_are_tagged(run_tagger):
    results = {'a.png': RESULTS['a.png'], 'c.png': (('sitting',), (0.9,))}
    generated = run_tagger(['a.png', 'broken.png', 'c.png'],
                           FakeTagger(results), keep={'sitting', 'standing'})
    assert generated == {'a.png': ['standing'], 'c.png': ['sitting']}


def read_review(path) -> list[list[str]]:
    with open(path, newline='', encoding='utf-8') as review_file:
        return list(csv.reader(review_file))


def test_flagged_tags_never_reach_the_caption(run_tagger):
    tagger = FakeTagger(RESULTS)
    generated = run_tagger(['a.png'], tagger, flagged={'from side'})
    assert generated == {'a.png': ['standing', 'smile', 'long hair']}
    assert tagger.unfiltered_batches == 0


def test_disagreements_and_flagged_tags_go_to_the_review_file(run_tagger,
                                                              tmp_path):
    review_path = tmp_path / 'review.csv'
    other = FakeTagger({'a.png': (('Long_Hair', 'from side', 'smile',
                                   'sitting'), (0.9, 0.9, 0.9, 0.5))})
    generated = run_tagger(['a.png'], FakeTagger(RESULTS), other,
                           flagged={'smile'},
                           review_file_path=str(review_path),
                           cross_check_model_id='other/tagger')
    assert generated == {'a.png': ['from side', 'long hair']}
    assert read_review(review_path) == [
        ['a.png', 'standing', WD_MODEL_ID, '0.900', 'disagreement'],
        ['a.png', 'smile', WD_MODEL_ID, '0.700', 'flagged'],
        ['a.png', 'sitting', 'other/tagger', '0.500', 'disagreement']]


def test_the_review_file_is_appended_to(run_tagger, tmp_path):
    review_path = tmp_path / 'review.csv'
    review_path.write_text('earlier,row,x,0.100,flagged\n', encoding='utf-8')
    run_tagger(['a.png'], FakeTagger(RESULTS), flagged={'smile'},
               review_file_path=str(review_path))
    assert read_review(review_path) == [
        ['earlier', 'row', 'x', '0.100', 'flagged'],
        ['a.png', 'smile', WD_MODEL_ID, '0.700', 'flagged']]


def test_a_flagged_list_filters_a_single_image(make_image, tmp_path,
                                               monkeypatch):
    """One image with no other filter would otherwise skip them entirely."""
    from auto_captioning import models_list

    class LoadableFakeTagger(FakeTagger):
        def __init__(self, captioning_thread_, caption_settings):
            super().__init__(RESULTS)

        def get_error_message(self):
            return None

        def load_processor_and_model(self):
            pass

        def monkey_patch_after_loading(self):
            pass

        def get_captioning_message(self, *args):
            return ''

    monkeypatch.setattr(models_list, 'get_model_class',
                        lambda model_id: LoadableFakeTagger)
    flagged_path = tmp_path / 'flagged.txt'
    flagged_path.write_text('Long_Hair\n', encoding='utf-8')
    model = ImageListModel(image_list_image_width=200, tag_separator=', ')
    model.beginResetModel()
    model.images = [make_image('a.png')]
    model.endResetModel()
    thread = CaptioningThread(
        None, model, [model.index(0)],
        {'model_id': WD_MODEL_ID,
         'caption_position': CaptionPosition.OVERWRITE_ALL_TAGS,
         'wd_tagger_settings': tagger_settings(
             flagged_list_path=str(flagged_path))},
        ', ', None)
    generated = []
    thread.caption_generated.connect(
        lambda index, caption, tags: generated.append(tags))
    thread.run_captioning()
    assert generated == [['standing', 'from side', 'smile']]


class TestValidation:
    """These fail before any model is loaded."""

    def run(self, **settings_overrides) -> CaptioningThread:
        thread = CaptioningThread(
            None, ImageListModel(200, ', '), [],
            {'model_id': WD_MODEL_ID, 'caption_position': 'x',
             'wd_tagger_settings': tagger_settings(**settings_overrides)},
            ', ', None)
        thread.run_captioning()
        return thread

    def test_a_missing_keep_list_is_an_error(self, tmp_path, capsys):
        thread = self.run(keep_list_path=str(tmp_path / 'missing.txt'))
        assert thread.is_error
        assert 'Could not read the tags to keep' in capsys.readouterr().out

    def test_an_empty_keep_list_is_an_error(self, tmp_path, capsys):
        """It would otherwise discard every tag."""
        path = tmp_path / 'keep.txt'
        path.write_text('\n', encoding='utf-8')
        thread = self.run(keep_list_path=str(path))
        assert thread.is_error
        assert 'no tags in it' in capsys.readouterr().out

    def test_a_missing_flagged_list_is_an_error(self, tmp_path, capsys):
        thread = self.run(flagged_list_path=str(tmp_path / 'missing.txt'))
        assert thread.is_error
        assert 'Could not read the flagged tags' in capsys.readouterr().out

    def test_a_captioner_cannot_cross_check(self, capsys):
        thread = self.run(cross_check_model_id='Qwen/Qwen3-VL-2B-Instruct')
        assert thread.is_error
        assert 'is not a tagger' in capsys.readouterr().out


class TestAddCaptionToTags:
    def test_appending_skips_tags_the_image_already_has(self):
        assert add_caption_to_tags(
            ['long hair', 'smile'], 'Long_Hair, standing',
            CaptionPosition.AFTER_LAST_TAG) == ['long hair', 'smile',
                                                'standing']

    def test_prepending_skips_them_too(self):
        assert add_caption_to_tags(
            ['smile'], 'standing, smile',
            CaptionPosition.BEFORE_FIRST_TAG) == ['standing', 'smile']

    def test_overwriting_replaces_everything(self):
        assert add_caption_to_tags(
            ['smile'], 'smile, standing',
            CaptionPosition.OVERWRITE_ALL_TAGS) == ['smile', 'standing']
