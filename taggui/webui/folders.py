import ctypes
import os
import stat
from concurrent.futures import Future
from pathlib import Path
from queue import Empty, Queue
from threading import BoundedSemaphore, Lock, Thread
from time import monotonic

from pydantic import BaseModel, Field, ValidationError

from .files import FolderTimeout, PathDenied, atomic_write, is_hidden, is_link


_folder_slots = BoundedSemaphore(4)
_max_folders = 1000
_max_listing_entries = 50000
_max_count_entries = 2048


def folder_io(action, *, timeout=3):
    # A Windows filesystem call can outlive the request. Keep stuck calls from
    # blocking shutdown or spawning an unlimited number of replacement threads.
    if not _folder_slots.acquire(blocking=False):
        raise FolderTimeout
    deadline = monotonic() + timeout
    result = Future()

    def work():
        try:
            result.set_result(action(deadline))
        except Exception as error:
            result.set_exception(error)
        finally:
            _folder_slots.release()

    try:
        Thread(target=work, daemon=True).start()
    except RuntimeError:
        _folder_slots.release()
        raise
    try:
        return result.result(timeout=max(0, deadline - monotonic()))
    except TimeoutError as error:
        raise FolderTimeout from error


def fixed_drive_paths() -> list[Path]:
    if os.name != 'nt':
        return []
    return [Path(name) for name in windows_fixed_drives(ctypes.windll.kernel32)]


def windows_fixed_drives(kernel, *, timeout=1.0) -> list[str]:
    try:
        mask = folder_io(lambda _deadline: kernel.GetLogicalDrives(), timeout=timeout)
    except FolderTimeout:
        return []
    names = [f'{chr(65 + index)}:\\' for index in range(26) if mask & (1 << index)]
    results = Queue()
    deadline = monotonic() + timeout

    def classify(name):
        # Drive type is all we need. Volume labels and free space can block.
        if kernel.GetDriveTypeW(ctypes.c_wchar_p(name)) == 3:  # DRIVE_FIXED
            results.put(name)
        else:
            results.put(None)

    # There are at most 26 one-shot probes at startup. A hung drive cannot
    # delay the results from other drives or hold the server open at shutdown.
    for name in names:
        Thread(target=classify, args=(name,), daemon=True).start()
    drives = []
    for _ in names:
        try:
            drive = results.get(timeout=max(0, deadline - monotonic()))
        except Empty:
            break
        if drive is not None:
            drives.append(drive)
    return sorted(drives)


def visible_info(entry):
    try:
        info = entry.stat(follow_symlinks=False)
    except OSError:
        return None
    return None if is_hidden(info, entry.name) or is_link(info) else info


def folder_details(path, suffixes, deadline):
    count = 0
    has_subfolders = False
    if monotonic() >= deadline:
        return None, False, None
    try:
        with os.scandir(path) as entries:
            for index, entry in enumerate(entries):
                if index >= _max_count_entries or monotonic() >= deadline:
                    return count, True, True if has_subfolders else None
                info = visible_info(entry)
                if info is None:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    has_subfolders = True
                elif stat.S_ISREG(info.st_mode) and Path(entry.name).suffix.lower() in suffixes:
                    count += 1
    except OSError:
        return None, False, None
    return count, False, has_subfolders


def browse_directory(files, absolute: str, deadline: float) -> dict:
    root, relative = files.locate(absolute)
    directory = files.directory(root, relative)
    base = files.roots[root]
    crumbs = [{'name': base.name or base.anchor, 'path': str(base)}]
    current = base
    for part in directory.relative_to(base).parts:
        current /= part
        crumbs.append({'name': part, 'path': str(current)})

    children = []
    truncated = False
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            if index >= _max_listing_entries or monotonic() >= deadline - 0.2:
                truncated = True
                break
            info = visible_info(entry)
            if info and stat.S_ISDIR(info.st_mode):
                children.append(entry.name)
    children.sort(key=str.casefold)
    details_until = min(deadline - 0.1, monotonic() + 0.5)
    rows = []
    for name in children[:_max_folders]:
        child = directory / name
        count, partial, has_subfolders = None, False, None
        if monotonic() < details_until:
            try:
                verified = files.directory(root, child.relative_to(base).as_posix())
                count, partial, has_subfolders = folder_details(
                    verified, files.suffixes, min(details_until, monotonic() + 0.025),
                )
            except (OSError, PathDenied):
                pass
        rows.append({'name': name, 'path': str(child), 'image_count': count,
                     'image_count_partial': partial, 'has_subfolders': has_subfolders})
    return {'path': str(directory), 'parent': crumbs[-2]['path'] if len(crumbs) > 1 else None,
            'breadcrumbs': crumbs, 'folders': rows,
            'truncated': truncated or len(children) > _max_folders}


class FolderChoice(BaseModel):
    path: str
    recursive: bool = False


class FolderState(BaseModel):
    pinned: list[str] = Field(default_factory=list)
    recent: list[str] = Field(default_factory=list)
    last_opened: FolderChoice | None = None


class FolderHistory:
    def __init__(self, files, path: Path):
        self.files = files
        self.path = path
        self.lock = Lock()

    def _allowed(self, path):
        try:
            self.files.locate(path)
        except PathDenied:
            return False
        return True

    def _load(self):
        try:
            state = FolderState.model_validate_json(self.path.read_bytes())
        except (FileNotFoundError, ValidationError):
            return FolderState()
        state.pinned = [path for path in state.pinned if self._allowed(path)]
        state.recent = [path for path in state.recent if self._allowed(path)][:10]
        if state.last_opened and not self._allowed(state.last_opened.path):
            state.last_opened = None
        return state

    def read(self):
        with self.lock:
            return self._load()

    def _update(self, change):
        with self.lock:
            state = self._load()
            before = state.model_dump()
            change(state)
            if state.model_dump() != before:
                atomic_write(self.path, state.model_dump_json(indent=2).encode('utf-8'),
                             lambda: self.path)
            return state

    def opened(self, path: str, recursive: bool):
        def change(state):
            state.last_opened = FolderChoice(path=path, recursive=recursive)
            state.recent = [path, *[item for item in state.recent if Path(item) != Path(path)]][:10]

        return self._update(change)

    def pin(self, path: str, pinned: bool):
        def change(state):
            if pinned:
                if Path(path) not in map(Path, state.pinned):
                    state.pinned.append(path)
            else:
                state.pinned = [item for item in state.pinned if Path(item) != Path(path)]

        return self._update(change)

    def clear_recent(self):
        return self._update(lambda state: state.recent.clear())
