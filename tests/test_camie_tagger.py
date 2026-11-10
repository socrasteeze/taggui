"""
Tests for `auto_captioning.models.camie_tagger_model`, with the ONNX session
faked and a small synthetic metadata file. What is pinned is what would yield
wrong tags rather than an error: which output is read, the sigmoid, the tag
order and categories, and the preprocessing.
"""
import json

import numpy as np
import pytest
from PIL import Image as PilImage

from auto_captioning.models import camie_tagger_model
from auto_captioning.models.camie_tagger_model import (IMAGENET_MEAN,
                                                       IMAGENET_STD,
                                                       PAD_COLOR,
                                                       CamieTaggerModel)

# index: (name, category), listed out of index order on purpose.
TAGS = {2: ('long_hair', 'general'), 0: ('rating_general', 'rating'),
        1: ('1girl', 'general'), 3: ('^_^', 'general'),
        4: ('hatsune_miku', 'character')}
IMAGE_SIZE = 8
OUTPUT_NAMES = ('initial_predictions', 'refined_predictions',
                'selected_candidates')


class FakeOutput:
    def __init__(self, name):
        self.name = name


class FakeInput:
    name = 'input'
    shape = ['batch_size', 3, IMAGE_SIZE, IMAGE_SIZE]


class FakeSession:
    """Returns fixed logits per output name, one row per image."""

    def __init__(self, output_names, logits):
        self.output_names = output_names
        self.logits = logits
        self.requested_outputs = []

    def get_inputs(self):
        return [FakeInput()]

    def get_outputs(self):
        return [FakeOutput(name) for name in self.output_names]

    def run(self, output_names, feeds):
        self.requested_outputs.append(list(output_names))
        batch_size = len(feeds['input'])
        return [np.array([self.logits[output_names[0]]] * batch_size,
                         dtype=np.float32)]


@pytest.fixture
def build_model(tmp_path, monkeypatch):
    (tmp_path / 'camie-tagger-v2.onnx').write_bytes(b'')
    metadata = {
        'model_info': {'img_size': IMAGE_SIZE},
        'dataset_info': {'tag_mapping': {
            'idx_to_tag': {str(index): name
                           for index, (name, _) in TAGS.items()},
            'tag_to_category': {name: category
                                for name, category in TAGS.values()}}}}
    (tmp_path / 'camie-tagger-v2-metadata.json').write_text(
        json.dumps(metadata), encoding='utf-8')

    def factory(output_names=OUTPUT_NAMES, logits=None):
        logits = logits or {
            'initial_predictions': [-9.0] * 5,
            'refined_predictions': [9.0, 2.0, 0.0, -9.0, 9.0],
            'selected_candidates': [0] * 5}
        session = FakeSession(output_names, logits)
        monkeypatch.setattr(camie_tagger_model, 'InferenceSession',
                            lambda *args, **kwargs: session)
        model = CamieTaggerModel(str(tmp_path))
        model.session_spy = session
        return model
    return factory


def settings(**overrides) -> dict:
    base = {'min_probability': 0.4, 'max_tags': 30, 'tags_to_exclude': '',
            'use_model_thresholds': True}
    base.update(overrides)
    return base


def generate(model, **overrides):
    return model.generate_tags(
        np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), np.float32),
        settings(**overrides))


def test_tags_are_read_in_index_order_and_normalised(build_model):
    assert build_model().tags == ['rating general', '1girl', 'long hair',
                                  '^_^', 'hatsune miku']


def test_the_refined_logits_are_read_and_get_a_sigmoid(build_model):
    model = build_model()
    tags, probabilities = generate(model)
    assert model.session_spy.requested_outputs == [['refined_predictions']]
    # Logits 9, 0 and 2 are probabilities of about 0.9999, 0.5 and 0.88.
    assert tags == ('hatsune miku', '1girl', 'long hair')
    assert probabilities == pytest.approx((1 / (1 + np.exp(-9)),
                                           1 / (1 + np.exp(-2)), 0.5))


def test_a_single_output_model_uses_that_output(build_model):
    model = build_model(output_names=('logits',),
                        logits={'logits': [0.0, 9.0, -9.0, -9.0, -9.0]})
    assert generate(model)[0] == ('1girl',)


def test_rating_tags_are_dropped(build_model):
    tags, _ = generate(build_model(), min_probability=0.0)
    assert 'rating general' not in tags
    assert len(tags) == 4


def test_min_probability_applies_to_every_category(build_model):
    tags, _ = generate(build_model(), min_probability=0.6)
    assert tags == ('hatsune miku', '1girl')


def test_a_batch_returns_one_result_per_image(build_model):
    model = build_model()
    arrays = [np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), np.float32)] * 3
    assert model.generate_tags_batch(arrays, settings()) == [
        generate(model)] * 3


class TestTransform:
    @staticmethod
    def normalised(color) -> np.ndarray:
        return ((np.array(color, np.float32) / 255
                 - np.array(IMAGENET_MEAN, np.float32))
                / np.array(IMAGENET_STD, np.float32))

    def test_output_is_channel_first_at_the_model_size(self, build_model):
        array = build_model().transform(PilImage.new('RGB', (30, 20)))
        assert array.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
        assert array.dtype == np.float32

    def test_the_short_side_is_truncated_and_centred_on_the_pad_color(
            self, build_model):
        # 5:3 scales to 8 x 4.8, truncated to 8 x 4 and pasted at row 2.
        # Rounding would give 8 x 5 at row 1.
        red = (200, 30, 40)
        array = build_model().transform(PilImage.new('RGB', (50, 30), red))
        rows = array[:, :, 0].T
        for row in (0, 1, 6, 7):
            assert rows[row] == pytest.approx(self.normalised(PAD_COLOR),
                                              abs=1e-5)
        for row in (2, 5):
            assert rows[row] == pytest.approx(self.normalised(red), abs=1e-5)

    def test_a_tall_image_is_padded_left_and_right(self, build_model):
        array = build_model().transform(PilImage.new('RGB', (30, 50),
                                                     (0, 0, 0)))
        assert array[:, 0, 0] == pytest.approx(self.normalised(PAD_COLOR),
                                               abs=1e-5)
        assert array[:, 0, 3] == pytest.approx(self.normalised((0, 0, 0)),
                                               abs=1e-5)


def test_the_wrapper_converts_straight_to_rgb():
    """The reference drops alpha rather than flattening it onto white."""
    pytest.importorskip('torch')
    from auto_captioning.models.camie_tagger import CamieTagger

    assert CamieTagger.image_mode == 'RGB'


def test_the_tagger_is_routed_and_shares_the_tagger_settings_panel():
    from auto_captioning.models_list import (RECOMMENDED_MODELS,
                                             get_model_class_location,
                                             is_tagger_model_id)

    assert 'Camais03/camie-tagger-v2' in RECOMMENDED_MODELS
    assert get_model_class_location('Camais03/camie-tagger-v2') == (
        'auto_captioning.models.camie_tagger', 'CamieTagger')
    assert is_tagger_model_id('Camais03/camie-tagger-v2')
