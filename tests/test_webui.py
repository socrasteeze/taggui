import os
import subprocess
from io import BytesIO
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from utils.enums import CaptionPosition
from webui import jobs
from webui.app import create_app
from webui.files import DatasetFiles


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
    assert client.get('/api/image?root=0&path=link/secret.png').status_code == 403
    assert client.get('/api/caption?root=0&path=a.png').status_code == 403
    assert client.put('/api/caption?root=0&path=a.png', json={
        'text': 'attempt', 'revision': '0' * 64,
    }).status_code == 403
    assert start_job(client, images=['link/secret.png']).status_code == 403
    assert (outside / 'secret.txt').read_text(encoding='utf-8') == 'outside'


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
    assert (root / 'a.txt').read_text(encoding='utf-8') == 'existing_tag, keep, a output'
    assert (root / 'z.txt').read_text(encoding='utf-8') == 'existing tag, a output'
    assert not (root / 'bad.txt').exists()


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
