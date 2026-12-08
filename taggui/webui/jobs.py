import logging
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from auto_captioning.models_list import (MODELS, get_model_class,
                                         is_group_separator)
from utils.caption_presets import CAPTION_PRESETS
from utils.enums import CaptionDevice, CaptionPosition

from .files import DatasetFiles


MODEL_IDS = tuple(dict.fromkeys([
    *(model for model in MODELS if not is_group_separator(model)),
    *(preset['model_id'] for preset in CAPTION_PRESETS.values()),
]))
HairMode = Literal['describe', 'omit', 'hairstyle']
GlassesMode = Literal['describe', 'omit']
logger = logging.getLogger('uvicorn.error')


class GenerationSettings(BaseModel, extra='forbid'):
    min_new_tokens: int = Field(1, ge=0, le=999)
    max_new_tokens: int = Field(100, ge=1, le=999)
    num_beams: int = Field(1, ge=1, le=99)
    length_penalty: float = Field(1, ge=-5, le=5)
    do_sample: bool = False
    temperature: float = Field(1, ge=0.01, le=2)
    top_k: int = Field(50, ge=0, le=200)
    top_p: float = Field(1, gt=0, le=1)
    repetition_penalty: float = Field(1, ge=1, le=2)
    no_repeat_ngram_size: int = Field(3, ge=0, le=5)

    @model_validator(mode='after')
    def check_token_range(self):
        if self.min_new_tokens > self.max_new_tokens:
            raise ValueError('Minimum tokens exceed maximum tokens.')
        return self


class TaggerSettings(BaseModel, extra='forbid'):
    show_probabilities: bool = True
    min_probability: float = Field(0.4, ge=0.01, le=1)
    character_min_probability: float = Field(0.85, ge=0.01, le=1)
    max_tags: int = Field(30, ge=1, le=999)
    use_model_thresholds: bool = True
    use_mcut: bool = False
    tags_to_exclude: str = ''


class CaptionSettings(BaseModel, extra='forbid'):
    model_id: str
    prompt: str = ''
    trigger: str = ''
    hair_mode: HairMode = 'describe'
    glasses_mode: GlassesMode = 'describe'
    leak_cleanup: bool = False
    caption_start: str = ''
    caption_position: CaptionPosition = CaptionPosition.BEFORE_FIRST_TAG
    device: CaptionDevice = CaptionDevice.GPU
    gpu_index: int = Field(0, ge=0, le=9)
    load_in_4_bit: bool = True
    remove_tag_separators: bool = True
    bad_words: str = ''
    forced_words: str = ''
    joycaption_tag_grounding: bool = False
    generation_parameters: GenerationSettings = Field(default_factory=GenerationSettings)
    wd_tagger_settings: TaggerSettings = Field(default_factory=TaggerSettings)


class JobRequest(BaseModel, extra='forbid'):
    root: int
    folder: str = ''
    recursive: bool = False
    images: list[str] | None = None
    settings: CaptionSettings


class ModelContext:
    """The subset of the desktop captioning thread and its parent used by models."""

    processor = None
    model = None

    class clear_console_text_edit_requested:
        @staticmethod
        def emit():
            pass

    def __init__(self, tag_separator: str, models_directory_path: Path | None):
        self.tag_separator = tag_separator
        self.models_directory_path = models_directory_path

    def parent(self):
        return self


class JobBusy(ValueError):
    pass


class CaptionJobs:
    def __init__(self, files: DatasetFiles):
        self.files = files
        self.lock = Lock()
        self.canceled = Event()
        self.state = None

    def start(self, root: int, images: list[str], settings: CaptionSettings) -> dict:
        with self.lock:
            if self.state and self.state['status'] in ('loading', 'running', 'canceling'):
                raise JobBusy('A caption job is already active.')
            self.canceled.clear()
            self.state = {
                'id': uuid4().hex, 'status': 'loading', 'total': len(images),
                'processed': 0, 'errors': [], 'previews': [],
            }
            worker = Thread(target=self.run, args=(root, images, settings),
                            name='TagGUI WebUI Captioner', daemon=True)
            try:
                worker.start()
            except RuntimeError:
                self.state = None
                raise
            return self.snapshot()

    def snapshot(self, error_offset=0, preview_offset=0):
        if self.state is None:
            return None
        return {**self.state, 'errors': self.state['errors'][error_offset:],
                'previews': self.state['previews'][preview_offset:]}

    def status(self, error_offset: int, preview_offset: int):
        with self.lock:
            return self.snapshot(error_offset, preview_offset)

    def cancel(self, job_id: str):
        with self.lock:
            if self.state is None or self.state['id'] != job_id:
                raise FileNotFoundError
            if self.state['status'] in ('loading', 'running'):
                self.canceled.set()
                self.state['status'] = 'canceling'
            return self.snapshot()

    def run(self, root: int, images: list[str], settings: CaptionSettings):
        final_status = 'completed'
        try:
            self.caption_images(root, images, settings)
        except Exception as error:
            self.record_error(None, error)
            final_status = 'failed'
        finally:
            with self.lock:
                self.state['status'] = 'canceled' if self.canceled.is_set() else final_status

    def caption_images(self, root: int, images: list[str], settings: CaptionSettings):
        if self.canceled.is_set():
            return
        context = ModelContext(self.files.separator, self.files.models_directory)
        model_class = get_model_class(settings.model_id)
        model = model_class(captioning_thread_=context,
                            caption_settings=settings.model_dump())
        error_message = model.get_error_message()
        if error_message:
            raise ValueError(error_message)
        model.load_processor_and_model()
        model.monkey_patch_after_loading()
        with self.lock:
            if not self.canceled.is_set():
                self.state['status'] = 'running'

        for relative in images:
            if self.canceled.is_set():
                break
            try:
                image, revision = self.files.model_image(root, relative)
                prompt = model.get_image_prompt(image)
                inputs = model.get_model_inputs(prompt, image)
                caption, preview = model.generate_caption(inputs, prompt)
                if self.canceled.is_set():
                    break
                if settings.caption_position == CaptionPosition.DO_NOT_ADD:
                    with self.lock:
                        self.state['previews'].append({
                            'path': relative, 'caption': preview if preview is not None else caption,
                        })
                else:
                    self.files.apply_caption(root, relative, caption,
                                             settings.caption_position, revision)
            except Exception as error:
                self.record_error(relative, error)
            with self.lock:
                self.state['processed'] += 1

    def record_error(self, relative: str | None, error: Exception):
        message = str(error) or type(error).__name__
        logger.warning('Captioning %s failed (%s).',
                       'setup' if relative is None else 'an image', type(error).__name__)
        with self.lock:
            self.state['errors'].append({'path': relative, 'message': message})
