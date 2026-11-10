"""
Tests for `WdTaggerModel`'s tag selection, with the ONNX session faked.

`wd_tagger` imports the captioning base class and so needs torch, which CI
does not install; the module is skipped there and runs on a full install.
"""
import csv

import numpy as np
import pytest

pytest.importorskip('torch')

from auto_captioning.models import wd_tagger
from auto_captioning.models.wd_tagger import WdTaggerModel

# name, category. WD categories: 9 rating, 0 general, 4 character.
TAG_ROWS = [('general', 9), ('sensitive', 9), ('1girl', 0), ('long_hair', 0),
            ('smile', 0), ('^_^', 0), ('hatsune_miku', 4), ('standing', 0)]


@pytest.fixture
def model(tmp_path, monkeypatch):
    (tmp_path / 'model.onnx').write_bytes(b'')
    with open(tmp_path / 'selected_tags.csv', 'w', newline='',
              encoding='utf-8') as tags_file:
        writer = csv.writer(tags_file)
        writer.writerow(['name', 'category'])
        writer.writerows(TAG_ROWS)
    monkeypatch.setattr(wd_tagger, 'InferenceSession',
                        lambda *args, **kwargs: None)
    return WdTaggerModel(str(tmp_path))


def settings(**overrides) -> dict:
    # The character threshold matches the general one unless a test sets it.
    base = {'min_probability': 0.4, 'character_min_probability': 0.4,
            'use_mcut': False, 'max_tags': 30, 'tags_to_exclude': ''}
    base.update(overrides)
    return base


def select(model, scores, **overrides):
    return model._tags_from_probabilities(
        np.array(scores, dtype=np.float32), settings(**overrides))


def test_rating_tags_are_dropped_and_names_are_normalised(model):
    tags, _ = select(model, [0.99, 0.99, 0.9, 0.8, 0.1, 0.7, 0.6, 0.5])
    assert tags == ('1girl', 'long hair', '^_^', 'hatsune miku', 'standing')


def test_a_score_equal_to_the_threshold_passes(model):
    tags, _ = select(model, [0, 0, 0.4, 0.39, 0, 0, 0, 0])
    assert tags == ('1girl',)


def test_tied_scores_keep_vocabulary_order(model):
    tags, _ = select(model, [0, 0, 0.5, 0.9, 0.5, 0.5, 0.9, 0.5])
    assert tags == ('long hair', 'hatsune miku', '1girl', 'smile', '^_^',
                    'standing')


def test_excluded_tags_do_not_use_up_the_limit(model):
    tags, probabilities = select(model, [0, 0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.45],
                                 tags_to_exclude='1girl', max_tags=2)
    assert tags == ('long hair', 'smile')
    assert probabilities == pytest.approx((0.8, 0.7))


def test_nothing_above_the_threshold_yields_no_tags(model):
    assert select(model, [0.9, 0.9, 0, 0, 0, 0, 0, 0]) == ((), ())


def test_selection_matches_a_plain_loop_on_random_scores(model):
    """The numpy path must pick exactly what the per-tag loop picked."""
    generator = np.random.default_rng(0)
    for _ in range(200):
        # One decimal place, so ties and exact-threshold scores are common.
        scores = generator.integers(0, 11, len(TAG_ROWS)).astype(
            np.float32) / 10
        max_tags = int(generator.integers(1, 9))
        expected = [(tag, score) for index, (tag, score)
                    in enumerate(zip(model.tags, scores))
                    if index not in model.rating_tags_indices
                    and not score < 0.4 and tag != 'smile']
        expected.sort(key=lambda pair: pair[1], reverse=True)
        expected = expected[:max_tags]
        tags, probabilities = select(model, scores, tags_to_exclude='smile',
                                     max_tags=max_tags)
        assert list(zip(tags, probabilities)) == expected


class TestCharacterThreshold:
    def test_character_tags_have_their_own_threshold(self, model):
        tags, _ = select(model, [0, 0, 0.5, 0.5, 0, 0, 0.8, 0],
                         character_min_probability=0.85)
        assert tags == ('1girl', 'long hair')

    def test_general_tags_ignore_the_character_threshold(self, model):
        tags, _ = select(model, [0, 0, 0.3, 0, 0, 0, 0.3, 0],
                         min_probability=0.5, character_min_probability=0.2)
        assert tags == ('hatsune miku',)

    def test_a_score_equal_to_either_threshold_passes(self, model):
        """In float32, 0.7 and 0.9 are below their float64 values."""
        tags, _ = select(model, [0, 0, 0.7, 0, 0, 0, 0.9, 0],
                         min_probability=0.7, character_min_probability=0.9)
        assert tags == ('hatsune miku', '1girl')


class TestMcut:
    def test_the_general_threshold_is_set_by_the_largest_gap(self, model):
        # General scores 0.9, 0.85, 0.3, 0.2, 0.1: the largest gap is
        # 0.85 -> 0.3, so the threshold is 0.575 whatever min_probability is.
        tags, _ = select(model, [0.99, 0.99, 0.9, 0.85, 0.3, 0.2, 0.95, 0.1],
                         use_mcut=True, min_probability=0.05)
        assert tags == ('hatsune miku', '1girl', 'long hair')

    def test_character_tags_keep_their_own_threshold(self, model):
        tags, _ = select(model, [0, 0, 0.9, 0.85, 0.3, 0.2, 0.5, 0.1],
                         use_mcut=True, character_min_probability=0.85)
        assert tags == ('1girl', 'long hair')

    def test_rating_scores_do_not_move_the_threshold(self, model):
        with_ratings = select(model, [0.99, 0.0, 0.6, 0.5, 0.2, 0.1, 0, 0.0],
                              use_mcut=True)
        without = select(model, [0.0, 0.99, 0.6, 0.5, 0.2, 0.1, 0, 0.0],
                         use_mcut=True)
        assert with_ratings == without
        assert with_ratings[0] == ('1girl', 'long hair')
