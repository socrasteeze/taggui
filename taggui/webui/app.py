from hashlib import sha256
from pathlib import Path
from secrets import compare_digest
from time import monotonic
from typing import get_args

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image as PilImage
from pydantic import BaseModel, Field

from auto_captioning.models_list import LEGACY_MODELS, is_tagger_model_id
from utils.caption_presets import (CAPTION_PRESETS, apply_caption_preset,
                                   build_character_prompt)
from utils.enums import CaptionDevice, CaptionPosition
from utils.image import split_tags

from .files import CaptionChanged, DatasetFiles, FolderTimeout, PathDenied
from .folders import FolderChoice, FolderHistory, browse_directory, folder_io
from .jobs import CaptionJobs, GlassesMode, HairMode, JobBusy, JobRequest, MODEL_IDS


STATIC = Path(__file__).with_name('static')
SESSION_COOKIE = 'taggui_session'


class SignIn(BaseModel):
    token: str


class CaptionEdit(BaseModel):
    text: str
    revision: str = Field(pattern='^[a-f0-9]{64}$')


class FolderPath(BaseModel):
    path: str


def create_app(files: DatasetFiles, token: str, *, state_path: Path | None = None) -> FastAPI:
    if not token or any(not 33 <= ord(char) <= 126 for char in token):
        raise ValueError('Use a non-empty access token with printable ASCII and no spaces.')
    secret = token.encode()
    session = sha256(b'TagGUI WebUI session\0' + secret).hexdigest()
    jobs = CaptionJobs(files)
    history = FolderHistory(files, state_path or files.cache.parent / '.webui-state.json')
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware('http')
    async def set_headers(request: Request, call_next):
        origin = request.headers.get('origin')
        expected_origin = f'{request.url.scheme}://{request.url.netloc}'
        if request.method in ('POST', 'PUT', 'DELETE') and origin and origin != expected_origin:
            response = JSONResponse({'detail': 'Use the WebUI origin.'}, status_code=403)
        else:
            response = await call_next(request)
        private = request.url.path.startswith('/api/') or 'token' in request.query_params
        response.headers['Cache-Control'] = 'no-store' if private else 'no-cache'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; "
            "form-action 'self'; frame-ancestors 'none'"
        )
        return response

    def sign_in(request: Request, response: Response, candidate: str):
        if not compare_digest(candidate.encode(), secret):
            raise HTTPException(401, 'Invalid access token.')
        response.set_cookie(SESSION_COOKIE, session, httponly=True, samesite='strict',
                            secure=request.url.scheme == 'https', max_age=30 * 86400)
        return response

    def require_auth(request: Request):
        authorization = request.headers.get('authorization', '')
        scheme, _, value = authorization.partition(' ')
        if scheme.lower() == 'bearer' and compare_digest(value.encode(), secret):
            return
        cookie = request.cookies.get(SESSION_COOKIE, '')
        if not compare_digest(cookie.encode(), session.encode()):
            raise HTTPException(401, 'Sign in to continue.',
                                headers={'WWW-Authenticate': 'Bearer'})

    @app.exception_handler(OSError)
    async def filesystem_error(_request, error):
        if isinstance(error, FileNotFoundError):
            return JSONResponse({'detail': 'The item is no longer available.'}, status_code=404)
        return JSONResponse({'detail': 'Could not access the requested file.'}, status_code=403)

    @app.exception_handler(PathDenied)
    async def path_error(_request, error):
        return JSONResponse({'detail': str(error)}, status_code=403)

    @app.exception_handler(FolderTimeout)
    async def folder_timeout(_request, _error):
        return JSONResponse({'detail': 'The folder did not answer in time.'}, status_code=504)

    @app.exception_handler(CaptionChanged)
    @app.exception_handler(JobBusy)
    async def conflict_error(_request, error):
        return JSONResponse({'detail': str(error)}, status_code=409)

    @app.get('/')
    def index(request: Request, token: str | None = None):
        if token is not None:
            return sign_in(request, RedirectResponse('/', status_code=303), token)
        return FileResponse(STATIC / 'index.html')

    @app.get('/manifest.webmanifest')
    def manifest():
        return FileResponse(STATIC / 'manifest.webmanifest',
                            media_type='application/manifest+json')

    @app.get('/sw.js')
    def service_worker():
        return FileResponse(STATIC / 'sw.js', media_type='text/javascript')

    @app.post('/api/session')
    def create_session(request: Request, body: SignIn):
        return sign_in(request, Response(status_code=204), body.token)

    @app.delete('/api/session')
    def clear_session(request: Request):
        response = Response(status_code=204)
        response.delete_cookie(SESSION_COOKIE, httponly=True, samesite='strict',
                               secure=request.url.scheme == 'https')
        return response

    api = APIRouter(prefix='/api', dependencies=[Depends(require_auth)])

    @api.get('/settings')
    def settings():
        return {
            'roots': [{'id': index, 'name': root.name or root.anchor}
                      for index, root in enumerate(files.roots)],
            'separator': files.separator,
            'models': [{'id': model, 'tagger': is_tagger_model_id(model),
                        'legacy': model in LEGACY_MODELS} for model in MODEL_IDS],
            'positions': {position.name: position.value for position in CaptionPosition},
            'devices': [device.value for device in CaptionDevice],
            'caption_presets': {name: apply_caption_preset({}, name)
                                for name in CAPTION_PRESETS},
            'caption_prompts': {
                hair: {glasses: build_character_prompt(hair, glasses)
                       for glasses in get_args(GlassesMode)}
                for hair in get_args(HairMode)
            },
        }

    @api.get('/drives')
    def drives():
        return [{'name': root.name or root.anchor, 'path': str(root),
                 'type': 'fixed' if files.fixed_drives else 'folder'} for root in files.roots]

    @api.get('/browse')
    def browse(path: str):
        return folder_io(lambda deadline: browse_directory(files, path, deadline))

    @api.get('/folder-history')
    def folder_history():
        return history.read()

    @api.put('/pins')
    def pin(body: FolderPath):
        root, relative = files.locate(body.path)
        path = folder_io(lambda _deadline: files.directory(root, relative))
        return history.pin(str(path), True)

    @api.delete('/pins')
    def unpin(path: str):
        root, relative = files.locate(path)
        return history.pin(str(files.roots[root] / relative), False)

    @api.delete('/recent')
    def clear_recent():
        return history.clear_recent()

    def read_folder(root: int, path: str, recursive: bool, deadline: float):
        images = []
        unreadable = 0
        paths = files.image_paths(root, path, recursive, deadline=deadline)
        for relative in sorted(paths, key=str.casefold):
            if monotonic() >= deadline:
                raise FolderTimeout
            try:
                tags = split_tags(files.read_caption(root, relative)['text'], files.separator)
            except (OSError, PathDenied):
                tags = []
                unreadable += 1
            images.append({'path': relative, 'tags': tags})
        return {'images': images, 'unreadable': unreadable}

    def absolute_folder(body: FolderChoice):
        root, relative = files.locate(body.path)

        def load(deadline):
            path = files.directory(root, relative)
            listing = read_folder(root, relative, body.recursive, deadline)
            return {'path': str(path), 'root': root, 'relative': relative, **listing}

        return folder_io(load, timeout=20)

    @api.post('/folder')
    def open_folder(body: FolderChoice):
        listing = absolute_folder(body)
        history.opened(listing['path'], body.recursive)
        return listing

    @api.get('/folder')
    def folder(root: int | None = None, path: str = '', recursive: bool = False):
        if root is None:
            return absolute_folder(FolderChoice(path=path, recursive=recursive))

        def load(deadline):
            directories = files.folders(root, path)
            return {'folders': directories, **read_folder(root, path, recursive, deadline)}

        return folder_io(load, timeout=20)

    @api.get('/image')
    def image(root: int, path: str, thumbnail: bool = False):
        try:
            preview = files.preview(root, path, thumbnail)
        except (PilImage.DecompressionBombError, PilImage.UnidentifiedImageError) as error:
            raise HTTPException(422, 'Could not decode the image.') from error
        return Response(preview, media_type='image/webp')

    @api.get('/caption')
    def read_caption(root: int, path: str):
        return files.read_caption(root, path)

    @api.put('/caption')
    def save_caption(root: int, path: str, body: CaptionEdit):
        return files.write_caption(root, path, body.text, body.revision)

    @api.post('/jobs', status_code=202)
    def start_captioning(body: JobRequest):
        if body.settings.model_id not in MODEL_IDS:
            raise HTTPException(422, 'Select a model from the list.')
        available = set(files.image_paths(body.root, body.folder, body.recursive))
        if body.images is None:
            images = sorted(available, key=str.casefold)
        else:
            images = list(dict.fromkeys(body.images))
            if not available.issuperset(images):
                raise PathDenied('Select images in the loaded folder.')
        if not images:
            raise HTTPException(422, 'Select at least one image.')
        return jobs.start(body.root, images, body.settings)

    @api.get('/jobs')
    def caption_status(errors: int = Query(0, ge=0), previews: int = Query(0, ge=0)):
        return jobs.status(errors, previews)

    @api.post('/jobs/{job_id}/cancel')
    def cancel_captioning(job_id: str):
        return jobs.cancel(job_id)

    app.include_router(api)
    app.mount('/assets', StaticFiles(directory=STATIC / 'assets'), name='assets')
    return app
