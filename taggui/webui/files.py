import os
import stat
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic

from PIL import Image as PilImage

from auto_captioning.tag_utils import merge_caption
from utils.enums import CaptionPosition
from utils.image import Image, load_oriented_image, split_tags
from utils.settings import get_image_suffixes, get_settings, get_tag_separator


class PathDenied(ValueError):
    pass


class CaptionChanged(ValueError):
    pass


class FolderTimeout(RuntimeError):
    pass


def is_link(info: os.stat_result) -> bool:
    return (stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ))


def is_hidden(info: os.stat_result, name: str) -> bool:
    return name.startswith('.') or bool(getattr(info, 'st_file_attributes', 0) & (
        stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_SYSTEM
    ))


def atomic_write(path: Path, data: bytes, validate):
    with NamedTemporaryFile(dir=path.parent, prefix='.taggui-', delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(data)
            file.close()
            if validate() != path:
                raise PathDenied('The destination changed.')
            temp.replace(path)
        finally:
            file.close()
            temp.unlink(missing_ok=True)


class DatasetFiles:
    def __init__(self, roots: list[Path], cache: Path, *, fixed_drives=False):
        # Default drives come from Windows. Probe them only when a user opens one.
        self.roots = (tuple(roots) if fixed_drives else
                      tuple(dict.fromkeys(root.resolve(strict=True) for root in roots)))
        self.fixed_drives = fixed_drives
        if not fixed_drives and not all(root.is_dir() for root in self.roots):
            raise ValueError('Each allowed root must be a directory.')
        self.cache = cache.parent.resolve(strict=True) / cache.name
        self.cache.mkdir(exist_ok=True)
        self.cache_file('')
        self.separator = get_tag_separator()
        if not self.separator:
            raise ValueError('Set a non-empty tag separator in TagGUI settings.')
        self.suffixes = set(get_image_suffixes()) - {'.', '.txt'}
        models_path = get_settings().value('models_directory_path', '', type=str)
        self.models_directory = Path(models_path).resolve() if models_path else None
        self.caption_lock = Lock()

    def locate(self, absolute: str) -> tuple[int, str]:
        """Find an allowed root lexically before making any filesystem calls."""
        raw = absolute.strip()
        if len(raw) >= 2 and raw[0] in "\"'" and raw[-1] == raw[0]:
            raw = raw[1:-1]
        raw = raw.replace('\\', '/')
        path = Path(raw)
        if (not path.is_absolute() or raw.startswith(('//?/', '//./'))
                or {'..', '.'}.intersection(raw.split('/'))):
            raise PathDenied('Enter an absolute folder path without traversal.')
        candidates = [index for index, root in enumerate(self.roots) if path.is_relative_to(root)]
        if not candidates:
            raise PathDenied('Path is outside the allowed roots.')
        index = min(candidates, key=lambda index: len(self.roots[index].parts))
        relative = path.relative_to(self.roots[index]).as_posix()
        relative = '' if relative == '.' else relative
        self.path_parts(relative)
        return index, relative

    @staticmethod
    def path_parts(relative: str) -> list[str]:
        parts = relative.split('/') if relative else []
        for part in parts:
            if (not part or part in ('.', '..') or part.endswith((' ', '.'))
                    or any(ord(char) < 32 or char in '\\:*?"<>|' for char in part)
                    or PureWindowsPath(part).is_reserved()):
                raise PathDenied('Invalid path.')
        return parts

    def resolve(self, root: int, relative: str, *, missing_leaf=False) -> Path:
        if not 0 <= root < len(self.roots):
            raise PathDenied('Select an allowed root.')
        base = self.roots[root]
        parts = self.path_parts(relative)

        if base.resolve(strict=True) != base or is_link(base.lstat()):
            raise PathDenied('The allowed root changed.')
        path = base
        for index, part in enumerate(parts):
            path /= part
            try:
                info = path.lstat()
            except FileNotFoundError:
                if missing_leaf and index == len(parts) - 1:
                    break
                raise
            if is_link(info):
                raise PathDenied('Linked paths are unavailable.')
        resolved = path.resolve()
        if not resolved.is_relative_to(base):
            raise PathDenied('Path is outside the allowed root.')
        return resolved

    def directory(self, root: int, relative: str) -> Path:
        path = self.resolve(root, relative)
        if not path.is_dir():
            raise FileNotFoundError(relative)
        return path

    def image(self, root: int, relative: str) -> Path:
        path = self.resolve(root, relative)
        if path.suffix.lower() not in self.suffixes or not path.is_file():
            raise FileNotFoundError(relative)
        return path

    def image_paths(self, root: int, relative: str, recursive: bool, *, deadline=None):
        directory = self.directory(root, relative)
        base = self.roots[root]
        pending = [directory]
        while pending:
            current = pending.pop()
            location = current.relative_to(base).as_posix() if current != base else ''
            current = self.directory(root, location)
            with os.scandir(current) as entries:
                for entry in entries:
                    if deadline is not None and monotonic() >= deadline:
                        raise FolderTimeout
                    info = entry.stat(follow_symlinks=False)
                    if is_link(info):
                        continue
                    path = Path(entry.path)
                    if stat.S_ISDIR(info.st_mode) and recursive:
                        if entry.name != 'original_images' and not is_hidden(info, entry.name):
                            pending.append(path)
                    elif stat.S_ISREG(info.st_mode) and path.suffix.lower() in self.suffixes:
                        yield path.relative_to(base).as_posix()

    def folders(self, root: int, relative: str) -> list[str]:
        directory = self.directory(root, relative)
        with os.scandir(directory) as entries:
            return sorted(
                (entry.name for entry in entries if entry.is_dir(follow_symlinks=False)
                 and not is_link(entry.stat(follow_symlinks=False))),
                key=str.casefold,
            )

    def sidecar(self, root: int, relative: str) -> Path:
        self.image(root, relative)
        path = self.resolve(root, Path(relative).with_suffix('.txt').as_posix(),
                            missing_leaf=True)
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                raise PathDenied('The caption path is unavailable.')
        except FileNotFoundError:
            pass
        return path

    def read_caption(self, root: int, relative: str) -> dict:
        path = self.sidecar(root, relative)
        try:
            contents = path.read_bytes()
        except FileNotFoundError:
            contents = b''
        # Match the desktop text reader's universal newlines and UTF-8 fallback.
        text = contents.decode('utf-8', errors='replace').replace('\r\n', '\n').replace('\r', '\n')
        return {'text': text, 'revision': sha256(contents).hexdigest()}

    def write_caption(self, root: int, relative: str, text: str, revision: str) -> dict:
        with self.caption_lock:
            current = self.read_caption(root, relative)
            if current['revision'] != revision:
                raise CaptionChanged('The caption changed. Reload it before saving.')
            if current['text'] == text:
                return current
            data = text.encode('utf-8', errors='replace')
            atomic_write(self.sidecar(root, relative), data,
                         lambda: self.sidecar(root, relative))
            return self.read_caption(root, relative)

    def apply_caption(self, root: int, relative: str, caption: str,
                      position: CaptionPosition, revision: str):
        current = self.read_caption(root, relative)
        tags = split_tags(current['text'], self.separator)
        updated = merge_caption(tags, caption, position, self.separator)
        if updated != tags:
            self.write_caption(root, relative, self.separator.join(updated), revision)

    def model_image(self, root: int, relative: str) -> tuple[Image, str]:
        current = self.read_caption(root, relative)
        return (Image(self.image(root, relative), None,
                      split_tags(current['text'], self.separator)), current['revision'])

    def cache_file(self, name: str) -> Path:
        if self.cache.resolve(strict=True) != self.cache or is_link(self.cache.lstat()):
            raise PathDenied('The thumbnail cache path changed.')
        path = self.cache / name
        try:
            if name and (is_link(path.lstat()) or not path.is_file()):
                raise PathDenied('Invalid thumbnail cache entry.')
        except FileNotFoundError:
            pass
        return path

    def preview(self, root: int, relative: str, thumbnail: bool) -> bytes:
        path = self.image(root, relative)
        signature = path.stat()
        key = f'v1:{path}:{signature.st_size}:{signature.st_mtime_ns}:{signature.st_ctime_ns}'
        name = sha256(os.fsencode(key)).hexdigest() + '.webp'
        if thumbnail:
            cached = self.cache_file(name)
            try:
                return cached.read_bytes()
            except FileNotFoundError:
                pass
        size = 320 if thumbnail else 2048
        with load_oriented_image(path) as image, BytesIO() as buffer:
            image.thumbnail((size, size), PilImage.Resampling.LANCZOS)
            image.save(buffer, 'WEBP', quality=82 if thumbnail else 92)
            data = buffer.getvalue()
        if thumbnail:
            atomic_write(cached, data, lambda: self.cache_file(name))
        return data
