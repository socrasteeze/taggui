"""
Camie Tagger v2 support: a Danbooru tagger with about 70k tags across general,
character, copyright, artist, meta, year and rating categories.

Only the model and its preprocessing differ from pixai-tagger, so the wrapper
reuses `PixaiTagger`. The inference lives in `camie_tagger_model.py`, which
needs no torch.
"""
from auto_captioning.models.camie_tagger_model import CamieTaggerModel
from auto_captioning.models.pixai_tagger import PixaiTagger
from auto_captioning.tag_utils import get_onnx_providers


class CamieTagger(PixaiTagger):
    # The reference converts straight to RGB rather than flattening alpha onto
    # a background.
    image_mode = 'RGB'
    model_display_name = 'Camie Tagger'

    def get_model(self):
        providers = get_onnx_providers(use_gpu=self.device.type == 'cuda',
                                       gpu_index=self.device.index or 0)
        return CamieTaggerModel(self.model_id, providers=providers)
