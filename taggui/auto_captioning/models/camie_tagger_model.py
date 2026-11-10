"""
Camie Tagger v2 ONNX inference.

Kept apart from the captioning-model wrapper in `camie_tagger.py` because none
of this needs torch, like `pixai_tagger_model.py`, whose tag selection it
reuses.

Everything below follows the model repo's own `onnx_inference.py` and the
`input_spec` / `output_spec` in its metadata file:
- RGB, aspect-preserving LANCZOS resize so the longer side is `img_size`
  (512), centred on a (124, 116, 104) canvas, then channel-first with
  ImageNet normalisation.
- The outputs are initial predictions, refined predictions and the selected
  candidate indices. The refined predictions are used, and they are logits.
- Tag names and categories ('general', 'character', 'rating', ...) come from
  `dataset_info.tag_mapping` in the metadata file.
"""
import json

import numpy as np
from onnxruntime import InferenceSession
from PIL import Image as PilImage

from auto_captioning.models.pixai_tagger_model import (PixaiTaggerModel,
                                                       get_model_file)
from auto_captioning.tag_utils import normalize_tag
from utils.onnx_preprocess import normalize, to_tensor

MODEL_FILE_NAME = 'camie-tagger-v2.onnx'
METADATA_FILE_NAME = 'camie-tagger-v2-metadata.json'
PAD_COLOR = (124, 116, 104)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CamieTaggerModel(PixaiTaggerModel):
    def __init__(self, model_id: str, providers: list | None = None):
        model_path = get_model_file(model_id, MODEL_FILE_NAME)
        metadata = json.loads(get_model_file(model_id, METADATA_FILE_NAME)
                              .read_text(encoding='utf-8'))
        self.inference_session = InferenceSession(
            str(model_path), providers=providers or ['CPUExecutionProvider'])
        self.image_size = metadata['model_info']['img_size']
        tag_mapping = metadata['dataset_info']['tag_mapping']
        names = [tag_mapping['idx_to_tag'][str(index)]
                 for index in range(len(tag_mapping['idx_to_tag']))]
        self.tags = [normalize_tag(name) for name in names]
        self.is_not_rating_tag = np.array(
            [tag_mapping['tag_to_category'][name] != 'rating'
             for name in names])
        # The model ships no per-category thresholds, so `Minimum
        # probability` applies to every tag.
        self.category_thresholds = {}

    def transform(self, image: PilImage.Image) -> np.ndarray:
        width, height = image.size
        if width > height:
            new_width = self.image_size
            new_height = int(new_width / (width / height))
        else:
            new_height = self.image_size
            new_width = int(new_height * (width / height))
        image = image.resize((new_width, new_height),
                             PilImage.Resampling.LANCZOS)
        canvas = PilImage.new('RGB', (self.image_size, self.image_size),
                              PAD_COLOR)
        canvas.paste(image, ((self.image_size - new_width) // 2,
                             (self.image_size - new_height) // 2))
        return normalize(to_tensor(canvas), IMAGENET_MEAN, IMAGENET_STD)

    def _predictions(self, batch: np.ndarray) -> np.ndarray:
        outputs = self.inference_session.get_outputs()
        output_name = outputs[1 if len(outputs) > 1 else 0].name
        input_name = self.inference_session.get_inputs()[0].name
        logits = self.inference_session.run(
            [output_name], {input_name: batch})[0].astype(np.float32)
        return 1 / (1 + np.exp(-logits))
