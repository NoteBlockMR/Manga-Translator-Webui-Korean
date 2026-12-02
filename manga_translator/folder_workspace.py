"""Originals, edit backups and translated files are separate for folder imports."""
import hashlib
import json
import shutil
import uuid
import re
from datetime import datetime
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

from . import config


def relative_page(state):
    relative = PurePosixPath(state['source_relative_path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('잘못된 폴더 내부 경로입니다.')
    return Path(*relative.parts)


def attach(state, raw, workspace=None):
    root = Path(state['folder_root'])
    group = hashlib.sha256(str(root).casefold().encode()).hexdigest()[:10]
    workspace = Path(workspace) if workspace is not None else config.ROOT / 'results' / 'folders' / f'{root.name[:48]}_{group}'
    relative = relative_page(state)
    # A changed source gets a new immutable version instead of overwriting it.
    original = workspace / 'original' / state['source_sha256'][:16] / relative
    original.parent.mkdir(parents=True, exist_ok=True)
    if not original.exists():
        temporary = original.with_suffix(original.suffix + '.tmp')
        temporary.write_bytes(raw)
        temporary.replace(original)
    (workspace / 'backup').mkdir(exist_ok=True)
    (workspace / 'translated').mkdir(exist_ok=True)
    state['folder_workspace'] = str(workspace)
    state['original_copy'] = str(original)


def backup_before_save(state, session_directory):
    if not state.get('folder_root') or not state.get('folder_workspace'):
        return None
    workspace = Path(state['folder_workspace'])
    relative = relative_page(state)
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    page_key = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:12]
    target = workspace / 'backup' / f'{relative.stem[:48]}_{page_key}' / f'{stamp}_{uuid.uuid4().hex[:6]}'
    temporary = target.with_name(target.name + '.pending')
    temporary.mkdir(parents=True)
    (temporary / 'project.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    shutil.copyfile(session_directory / 'original.png', temporary / 'original.png')
    masks = temporary / 'regions'
    masks.mkdir()
    for region in state['regions']:
        for kind in ('bubble', 'ink', 'crop'):
            name = f"{region['id']}_{kind}.png"
            shutil.copyfile(session_directory / 'regions' / name, masks / name)
    previous = session_directory / 'translated.png'
    versioned = state.get('output_file', '')
    if re.fullmatch(r'outputs/[0-9]+_[0-9a-f]{12}\.png', versioned) and (session_directory / versioned).is_file():
        previous = session_directory / versioned
    if previous.exists():
        shutil.copyfile(previous, temporary / 'previous-translated.png')
    temporary.replace(target)
    return str(target)


def save_translation(state, session_directory):
    if not state.get('folder_root') or not state.get('folder_workspace'):
        return
    relative = relative_page(state)
    # Include the source extension to avoid foo.jpg/foo.png collisions.
    name = f'{relative.stem}_{relative.suffix.lstrip(".")}_ko.png'
    target = Path(state['folder_workspace']) / 'translated' / relative.parent / name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.png.tmp')
    source = session_directory / 'translated.png'
    versioned = state.get('output_file', '')
    if re.fullmatch(r'outputs/[0-9]+_[0-9a-f]{12}\.png', versioned) and (session_directory / versioned).is_file():
        source = session_directory / versioned
    shutil.copyfile(source, temporary)
    temporary.replace(target)
    state['saved_output'] = str(target)
