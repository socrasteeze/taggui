import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from utils import caption_presets
from utils.caption_presets import KREA_MODEL_ID, apply_caption_preset, build_character_prompt
from utils.enums import CaptionDevice, CaptionPosition
from webui import __main__ as launcher, folders, jobs
from webui.app import create_app
from webui.files import DatasetFiles, FolderTimeout


TOKEN = 'test-access-token'
AUTH = {'Authorization': f'Bearer {TOKEN}'}
MODEL_ID = 'SmilingWolf/wd-eva02-large-tagger-v3'


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / 'images'
    root.mkdir()
    cache = tmp_path / 'cache'
    return root, DatasetFiles([root], cache)


@pytest.fixture
def client(dataset):
    _, files = dataset
    return TestClient(create_app(files, TOKEN), headers=AUTH)


def make_image(path, color='green'):
    Image.new('RGB', (480, 240), color).save(path)


def test_auth_query_cookie_and_no_store(dataset):
    _, files = dataset
    client = TestClient(create_app(files, TOKEN), base_url='https://testserver')
    for url in ('/api/settings', '/api/folder?root=0', '/api/jobs',
                '/api/image?root=0&path=test.png', '/api/caption?root=0&path=test.png'):
        denied = client.get(url)
        assert denied.status_code == 401
        assert denied.headers['Cache-Control'] == 'no-store'
    assert client.get('/api/settings', headers=AUTH).status_code == 200
    assert client.get('/?token=wrong').status_code == 401
    assert client.get('/api/settings?token=' + TOKEN).status_code == 401
    redirect = client.get('/?token=' + TOKEN, follow_redirects=False)
    assert redirect.status_code == 303
    assert redirect.headers['location'] == '/'
    assert redirect.headers['Cache-Control'] == 'no-store'
    cookie = redirect.headers['Set-Cookie']
    assert all(value in cookie for value in ('HttpOnly', 'Secure', 'SameSite=strict'))
    assert TOKEN not in cookie
    assert client.get('/api/settings').status_code == 200
    assert client.delete('/api/session', headers={'Origin': 'https://other.test'}).status_code == 403
    assert client.delete('/api/session').status_code == 204
    assert client.get('/api/settings').status_code == 401
    login = client.post('/api/session', json={'token': TOKEN},
                        headers={'Origin': 'https://testserver'})
    assert login.status_code == 204
    assert client.get('/api/settings').status_code == 200


def test_caption_presets_in_authenticated_settings(dataset, client):
    _, files = dataset
    assert TestClient(create_app(files, TOKEN)).get('/api/settings').status_code == 401
    response = client.get('/api/settings')
    assert response.status_code == 200
    settings = response.json()
    presets = settings['caption_presets']
    assert set(presets) == {
        'Krea Character - Hair Describe',
        'Krea Character - Hair Omit',
        'Krea Character - Hairstyle Only',
    }
    for name, preset in presets.items():
        assert preset == apply_caption_preset({}, name)
        jobs.CaptionSettings.model_validate(preset)
    assert [model for model in settings['models'] if model['id'] == KREA_MODEL_ID] == [
        {'id': KREA_MODEL_ID, 'tagger': False, 'legacy': False},
    ]
    assert settings['caption_prompts'] == {
        hair: {glasses: build_character_prompt(hair, glasses)
               for glasses in ('describe', 'omit')}
        for hair in ('describe', 'omit', 'hairstyle')
    }


@pytest.mark.parametrize('relative', [
    '../out.png', '/out.png', 'D:/out.png', r'..\out.png', 'nested/../../out.png',
    'nested//out.png', 'file.png:stream', 'NUL.png', 'nested./out.png',
])
def test_path_restriction(client, relative):
    for endpoint in ('folder', 'image', 'caption'):
        response = client.get('/api/' + endpoint, params={'root': 0, 'path': relative})
        assert response.status_code == 403
    assert client.get('/api/folder', params={'root': 1}).status_code == 403


def directory_link(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != 'nt':
            raise
        subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(link), str(target)],
                       check=True, capture_output=True)


def test_links_block_browsing_reads_writes_and_jobs(dataset, client, tmp_path):
    root, _ = dataset
    outside = tmp_path / 'outside'
    outside.mkdir()
    make_image(outside / 'secret.png')
    (outside / 'secret.txt').write_text('outside', encoding='utf-8')
    directory_link(root / 'link', outside)
    make_image(root / 'a.png')
    directory_link(root / 'a.txt', outside)
    listing = client.get('/api/folder?root=0&recursive=true').json()
    assert listing == {'folders': [], 'images': [{'path': 'a.png', 'tags': []}], 'unreadable': 1}
    assert client.get('/api/folder?root=0&path=link').status_code == 403
    assert client.get('/api/browse', params={'path': str(root / 'link')}).status_code == 403
    assert client.post('/api/folder', json={'path': str(root / 'link')}).status_code == 403
    assert client.put('/api/pins', json={'path': str(root / 'link')}).status_code == 403
    assert client.get('/api/image?root=0&path=link/secret.png').status_code == 403
    assert client.get('/api/caption?root=0&path=a.png').status_code == 403
    assert client.put('/api/caption?root=0&path=a.png', json={
        'text': 'attempt', 'revision': '0' * 64,
    }).status_code == 403
    assert start_job(client, images=['link/secret.png']).status_code == 403
    assert (outside / 'secret.txt').read_text(encoding='utf-8') == 'outside'


def test_picker_routes_require_auth(dataset):
    root, files = dataset
    with TestClient(create_app(files, TOKEN)) as client:
        for method, url in (
            ('GET', '/api/drives'), ('GET', '/api/browse'), ('GET', '/api/folder-history'),
            ('POST', '/api/folder'), ('PUT', '/api/pins'), ('DELETE', '/api/pins'),
            ('DELETE', '/api/recent'),
        ):
            denied = client.request(method, url, params={'path': str(root)})
            assert denied.status_code == 401, (method, url)
            assert denied.headers['Cache-Control'] == 'no-store'


def test_picker_browses_and_opens_absolute_paths(dataset, client, tmp_path):
    root, _ = dataset
    for name in ('Zoo', 'alpha/nested', '.hidden', 'empty'):
        (root / name).mkdir(parents=True)
    if os.name == 'nt':
        import ctypes

        for flag, name in ((2, 'WinHidden'), (4, 'WinSystem')):
            (root / name).mkdir()
            assert ctypes.windll.kernel32.SetFileAttributesW(str(root / name), flag)
    make_image(root / 'alpha' / 'direct.PNG')
    make_image(root / 'alpha' / 'nested' / 'inside.png')
    (root / 'alpha' / 'notes.txt').touch()
    assert client.get('/api/drives').json() == [
        {'name': root.name, 'path': str(root), 'type': 'folder'},
    ]
    listing = client.get('/api/browse', params={'path': str(root)}).json()
    assert listing['parent'] is None
    assert listing['breadcrumbs'] == [{'name': root.name, 'path': str(root)}]
    assert [row['name'] for row in listing['folders']] == ['alpha', 'empty', 'Zoo']
    alpha, empty, _ = listing['folders']
    assert alpha == {'name': 'alpha', 'path': str(root / 'alpha'), 'image_count': 1,
                     'image_count_partial': False, 'has_subfolders': True}
    assert empty['image_count'] == 0 and empty['has_subfolders'] is False
    nested = root / 'alpha' / 'nested'
    pasted = f'  "{nested.as_posix()}"  '
    listing = client.get('/api/browse', params={'path': pasted}).json()
    assert listing['path'] == str(nested)
    assert listing['parent'] == str(nested.parent)
    assert [crumb['name'] for crumb in listing['breadcrumbs']] == ['images', 'alpha', 'nested']
    response = client.post('/api/folder', json={'path': f"'{nested.parent}'", 'recursive': True})
    assert response.status_code == 200
    assert response.json() == {
        'root': 0, 'path': str(nested.parent), 'relative': 'alpha', 'unreadable': 0,
        'images': [{'path': 'alpha/direct.PNG', 'tags': []},
                   {'path': 'alpha/nested/inside.png', 'tags': []}],
    }
    for denied in (tmp_path, root / '..' / root.name, tmp_path / 'images-other'):
        assert client.get('/api/browse', params={'path': str(denied)}).status_code == 403
        assert client.get('/api/folder', params={'path': str(denied)}).status_code == 403
        assert client.post('/api/folder', json={'path': str(denied)}).status_code == 403
        assert client.put('/api/pins', json={'path': str(denied)}).status_code == 403


def test_picker_count_and_io_bounds(dataset, client, monkeypatch):
    root, _ = dataset
    child = root / 'child'
    child.mkdir()
    for name in ('a.png', 'b.png'):
        (child / name).touch()
    monkeypatch.setattr(folders, '_max_count_entries', 1)
    row, = client.get('/api/browse', params={'path': str(root)}).json()['folders']
    assert row['image_count'] == 1
    assert row['image_count_partial'] is True
    assert row['has_subfolders'] is None
    release = Event()
    try:
        with pytest.raises(FolderTimeout):
            folders.folder_io(lambda _: release.wait(4), timeout=0.02)
    finally:
        release.set()


def test_windows_type_probe_skips_network_optical_and_stuck_drives():
    class Kernel:
        def GetLogicalDrives(self):
            return sum(1 << (ord(letter) - ord('A')) for letter in 'CDEFZ')

        def GetDriveTypeW(self, path):
            kind = {'C': 3, 'D': 5, 'E': 3, 'F': 4, 'Z': 1}[path.value[0]]
            if path.value[0] == 'Z':
                release.wait(4)
            return kind

    release = Event()
    try:
        assert folders.windows_fixed_drives(Kernel(), timeout=0.25) == ['C:\\', 'E:\\']
        assert not release.is_set()
    finally:
        release.set()


def test_shared_history_survives_restart_and_clear(dataset, tmp_path):
    root, files = dataset
    state_path = tmp_path / '.webui-state.json'
    directories = [root / f'folder-{i}' for i in range(11)]
    with TestClient(create_app(files, TOKEN, state_path=state_path), headers=AUTH) as first:
        assert first.get('/api/folder-history').json() == {
            'pinned': [], 'recent': [], 'last_opened': None,
        }
        assert not state_path.exists()
        for directory in directories:
            directory.mkdir()
            assert first.post('/api/folder', json={'path': str(directory)}).status_code == 200
        for _ in range(2):
            assert first.put('/api/pins', json={'path': str(directories[0])}).status_code == 200
        last = {'path': str(directories[4]), 'recursive': True}
        assert first.post('/api/folder', json=last).status_code == 200
        assert first.post('/api/folder', json={'path': str(root / 'missing')}).status_code == 404

    with TestClient(create_app(files, TOKEN, state_path=state_path), headers=AUTH) as second:
        history = second.get('/api/folder-history').json()
        assert history['pinned'] == [str(directories[0])]
        assert history['last_opened'] == last
        assert history['recent'] == [str(directories[4])] + [
            str(path) for path in reversed(directories[1:]) if path != directories[4]
        ]
        assert second.delete('/api/recent').json()['recent'] == []
        assert second.get('/api/folder', params=last).status_code == 200
        assert second.get('/api/folder-history').json()['recent'] == []
        directories[0].rmdir()
        assert second.delete('/api/pins', params={'path': str(directories[0])}).json()['pinned'] == []

    restricted = DatasetFiles([directories[-1]], files.cache)
    with TestClient(create_app(restricted, TOKEN, state_path=state_path), headers=AUTH) as third:
        assert third.get('/api/folder-history').json() == {
            'pinned': [], 'recent': [], 'last_opened': None,
        }


@pytest.mark.parametrize('contents', [None, '{}', '{"allowed_roots": []}'])
def test_launcher_defaults_without_configured_roots(tmp_path, monkeypatch, contents):
    config_path = tmp_path / 'webui_config.json'
    if contents is not None:
        config_path.write_text(contents, encoding='utf-8')
    root = tmp_path / 'fixed-drive'
    root.mkdir()
    monkeypatch.setattr(launcher, 'REPO', tmp_path)
    monkeypatch.setattr(launcher, 'DEFAULT_HF_HOME', tmp_path / 'absent')
    monkeypatch.setattr(folders, 'fixed_drive_paths', lambda: [root])
    monkeypatch.setattr(sys, 'argv', ['taggui-webui'])
    monkeypatch.setenv('TAGGUI_WEBUI_TOKEN', TOKEN)
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.delenv('HF_HUB_OFFLINE', raising=False)
    launched = []

    def run(app, **kwargs):
        with TestClient(app, headers=AUTH) as client:
            assert client.get('/api/drives').json() == [
                {'name': root.name, 'path': str(root), 'type': 'fixed'},
            ]
        assert 'HF_HOME' not in os.environ and 'HF_HUB_OFFLINE' not in os.environ
        launched.append((kwargs['host'], kwargs['port']))

    monkeypatch.setattr(launcher.uvicorn, 'run', run)
    launcher.main()
    assert launched == [('0.0.0.0', 7870)]


def test_config_hf_home_and_offline(tmp_path, monkeypatch):
    fallback = tmp_path / 'hf_cache'
    fallback.mkdir()
    monkeypatch.setattr(launcher, 'DEFAULT_HF_HOME', fallback)
    monkeypatch.delenv('HF_HOME', raising=False)
    monkeypatch.delenv('HF_HUB_OFFLINE', raising=False)
    configure = launcher.configure_hugging_face
    configure(launcher.Config(), tmp_path)
    assert Path(os.environ['HF_HOME']) == fallback
    assert 'HF_HUB_OFFLINE' not in os.environ
    monkeypatch.setenv('HF_HOME', str(tmp_path / 'from-env'))
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    configure(launcher.Config(), tmp_path)
    assert Path(os.environ['HF_HOME']) == tmp_path / 'from-env'
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    monkeypatch.delenv('HF_HUB_OFFLINE')
    configure(launcher.Config(hf_home=Path('configured'), offline=True), tmp_path)
    assert Path(os.environ['HF_HOME']) == tmp_path / 'configured'
    assert os.environ['HF_HUB_OFFLINE'] == '1'


def test_folder_configured_formats_and_caption_roundtrip(dataset, client, clean_settings):
    root, files = dataset
    for directory in ('nested', 'original_images'):
        (root / directory).mkdir()
        make_image(root / directory / 'image.png')
    path = root / 'a ü.PNG'
    make_image(path)
    before = path.read_bytes()
    (root / 'notes.md').touch()
    caption_url = '/api/caption'
    params = {'root': 0, 'path': path.name}
    initial = client.get(caption_url, params=params).json()
    assert initial['text'] == ''
    first = client.put(caption_url, params=params, json={
        'text': 'green, naïve', 'revision': initial['revision'],
    })
    assert first.status_code == 200
    assert path.with_suffix('.txt').read_bytes() == 'green, naïve'.encode()
    assert client.get(caption_url, params=params).json() == first.json()
    assert client.put(caption_url, params=params, json={
        'text': 'stale edit', 'revision': initial['revision'],
    }).status_code == 409
    assert path.read_bytes() == before
    assert client.get('/api/folder?root=0').json() == {
        'folders': ['nested', 'original_images'],
        'images': [{'path': path.name, 'tags': ['green', 'naïve']}],
        'unreadable': 0,
    }
    recursive = client.get('/api/folder?root=0&recursive=true').json()
    assert [item['path'] for item in recursive['images']] == [path.name, 'nested/image.png']
    clean_settings.setValue('tag_separator', '|')
    clean_settings.setValue('insert_space_after_tag_separator', False)
    clean_settings.setValue('image_list_file_formats', 'png, .bmp')
    make_image(root / 'b.bmp')
    make_image(root / 'excluded.jpg')
    path.with_suffix('.txt').write_text(' green | naïve ', encoding='utf-8')
    configured = TestClient(create_app(DatasetFiles([root], files.cache), TOKEN), headers=AUTH)
    assert configured.get('/api/settings').json()['separator'] == '|'
    assert configured.get('/api/folder?root=0').json()['images'] == [
        {'path': path.name, 'tags': ['green', 'naïve']}, {'path': 'b.bmp', 'tags': []},
    ]


def test_thumbnail_cache_and_static_shell(dataset, client):
    root, files = dataset
    path = root / 'sample.tiff'
    make_image(path)
    url = '/api/image?root=0&path=sample.tiff'
    thumb = client.get(url + '&thumbnail=true')
    assert thumb.headers['Content-Type'] == 'image/webp'
    assert thumb.headers['Cache-Control'] == 'no-store'
    assert Image.open(BytesIO(thumb.content)).size == (320, 160)
    cache_entries = list(files.cache.glob('*.webp'))
    assert len(cache_entries) == 1
    assert cache_entries[0].read_bytes() == thumb.content
    assert client.get(url + '&thumbnail=true').content == thumb.content
    make_image(path, color='blue')
    assert client.get(url + '&thumbnail=true').content != thumb.content
    assert Image.open(BytesIO(client.get(url).content)).size == (480, 240)
    assert client.get('/api/image?root=0&path=missing.png').status_code == 404
    assert '/manifest.webmanifest' in client.get('/').text
    manifest = client.get('/manifest.webmanifest').json()
    assert manifest['display'] == 'standalone'
    for icon in manifest['icons']:
        assert client.get(icon['src']).status_code == 200
    assert client.get('/sw.js').status_code == 200
    assert MODEL_ID in [model['id'] for model in client.get('/api/settings').json()['models']]


def start_job(client, *, images=None, **settings):
    return client.post('/api/jobs', json={
        'root': 0, 'images': images, 'settings': {'model_id': MODEL_ID, **settings},
    })


def wait_for_job(client):
    deadline = monotonic() + 8
    while monotonic() < deadline:
        job = client.get('/api/jobs').json()
        if job['status'] in ('completed', 'canceled', 'failed'):
            return job
        sleep(0.02)
    pytest.fail('The caption job did not finish.')


class FakeModel:
    def __init__(self, captioning_thread_, caption_settings):
        self.context = captioning_thread_
        self.settings = caption_settings

    def get_error_message(self):
        return None

    def load_processor_and_model(self):
        pass

    def monkey_patch_after_loading(self):
        pass

    def get_image_prompt(self, image):
        return self.settings['prompt']

    def get_model_inputs(self, prompt, image):
        if image.path.name == 'bad.png':
            raise ValueError('Synthetic decode error.')
        return image

    def generate_caption(self, inputs, prompt):
        return 'existing tag, ' + self.settings['caption_start'] + prompt, 'preview'


def test_caption_job_reuses_model_and_continues_after_error(dataset, client, monkeypatch):
    root, _ = dataset
    for name in ('a', 'bad', 'z'):
        make_image(root / f'{name}.png')
    (root / 'a.txt').write_text('existing_tag, keep', encoding='utf-8')
    loaded = []

    class CountingModel(FakeModel):
        def load_processor_and_model(self):
            loaded.append(self.settings)
            assert self.context.tag_separator == ', '

    monkeypatch.setattr(jobs, 'get_model_class', lambda _: CountingModel)
    assert start_job(client, model_id='D:/untrusted').status_code == 422
    assert start_job(client, images=[]).status_code == 422
    result = start_job(client, prompt='output', caption_start='a ',
                       caption_position=CaptionPosition.AFTER_LAST_TAG,
                       generation_parameters={'max_new_tokens': 55})
    assert result.status_code == 202
    done = wait_for_job(client)
    assert done['status'] == 'completed'
    assert done['processed'] == done['total'] == 3
    assert done['errors'] == [{'path': 'bad.png', 'message': 'Synthetic decode error.'}]
    assert len(loaded) == 1
    assert loaded[0]['generation_parameters']['max_new_tokens'] == 55
    assert loaded[0]['trigger'] == ''
    assert loaded[0]['hair_mode'] == loaded[0]['glasses_mode'] == 'describe'
    assert loaded[0]['leak_cleanup'] is False
    assert (root / 'a.txt').read_text(encoding='utf-8') == 'existing_tag, keep, a output'
    assert (root / 'z.txt').read_text(encoding='utf-8') == 'existing tag, a output'
    assert not (root / 'bad.txt').exists()


@pytest.mark.parametrize('field', ['hair_mode', 'glasses_mode'])
def test_caption_job_rejects_invalid_appearance_mode(client, field):
    response = start_job(client, model_id=KREA_MODEL_ID, **{field: 'invalid'})
    assert response.status_code == 422
    assert response.json()['detail'][0]['loc'] == ['body', 'settings', field]


@pytest.mark.parametrize(('trigger', 'model_prefix', 'expected_prefix'), [
    (' krea01 ', 'krea01, krea01, ', 'krea01, '),
    ('', '', ''),
])
def test_krea_job_postprocesses_caption(dataset, client, monkeypatch, trigger,
                                       model_prefix, expected_prefix):
    torch = pytest.importorskip('torch')
    model_class = jobs.get_model_class(KREA_MODEL_ID)
    root, _ = dataset
    make_image(root / 'sample.png')
    eyewear = 'The subject wears glasses.'
    scene = 'The subject walks.'

    def normalize_appearance(appearance):
        assert appearance == {'hair': 'omit', 'glasses': 'omit'}
        return appearance

    lds = SimpleNamespace(
        normalize_appearance=normalize_appearance,
        caption_has_identity_leak=lambda text, appearance: eyewear in text,
        drop_identity_sentences=lambda text, appearance: text.replace(eyewear, '').strip(),
    )
    monkeypatch.setattr(caption_presets, '_load_lds', lambda root: (lds, None))

    class FakeKreaModel(model_class):
        def get_error_message(self):
            return None

        def load_processor_and_model(self):
            self.model = SimpleNamespace(generate=lambda **kwargs: torch.tensor([[0, 1]]))
            self.processor = SimpleNamespace(
                tokenizer=object(),
                batch_decode=lambda *args, **kwargs: [f'{model_prefix}{eyewear} {scene}'],
            )

        def get_model_inputs(self, prompt, image):
            self.input_length = 1
            return {}

    monkeypatch.setattr(jobs, 'get_model_class', lambda _: FakeKreaModel)
    preset = apply_caption_preset({}, 'Krea Character - Hair Omit')
    preset.update(trigger=trigger, glasses_mode='omit', device=CaptionDevice.CPU)
    assert start_job(client, **preset).status_code == 202
    done = wait_for_job(client)
    assert done['status'] == 'completed'
    assert done['errors'] == []
    assert (root / 'sample.txt').read_text(encoding='utf-8') == expected_prefix + scene


def test_caption_job_cancel_and_preview(dataset, client, monkeypatch):
    root, _ = dataset
    make_image(root / 'a.png')
    make_image(root / 'b.png')
    generating = Event()
    finish = Event()

    class BlockingModel(FakeModel):
        def generate_caption(self, inputs, prompt):
            generating.set()
            assert finish.wait(8)
            return super().generate_caption(inputs, prompt)

    monkeypatch.setattr(jobs, 'get_model_class', lambda _: BlockingModel)
    result = start_job(client, images=['a.png'])
    assert result.status_code == 202
    try:
        assert generating.wait(8)
        assert start_job(client).status_code == 409
        canceled = client.post('/api/jobs/' + result.json()['id'] + '/cancel')
        assert canceled.json()['status'] == 'canceling'
    finally:
        finish.set()
    assert wait_for_job(client)['status'] == 'canceled'
    assert not (root / 'a.txt').exists()
    assert start_job(client, images=['b.png'],
                     caption_position=CaptionPosition.DO_NOT_ADD).status_code == 202
    done = wait_for_job(client)
    assert done['previews'] == [{'path': 'b.png', 'caption': 'preview'}]
    assert not (root / 'b.txt').exists()
