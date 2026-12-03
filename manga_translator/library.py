"""Local image folder discovery and idempotent imports into the WebUI."""
import hashlib
import json
import os
import re
import warnings
import io
from pathlib import Path

from PIL import Image, ImageOps

from . import config, storage, folder_workspace
from .effects import is_excluded


def natural_key(value):
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r'(\d+)', str(value))]


def page_order(state):
    return (natural_key(state.get('source_path', state.get('source_relative_path', state['filename']))),
            state.get('archive_order', 0), state['id'])


def previous_context(state):
    group = state.get('folder_root') or state.get('collection_id')
    if not group:
        return ''
    earlier = []
    for path in config.DATA.glob('*/project.json'):
        try:
            candidate = json.loads(path.read_text(encoding='utf-8'))
            if ((candidate.get('folder_root') or candidate.get('collection_id')) == group and candidate['id'] != state['id']
                    and page_order(candidate) < page_order(state)):
                earlier.append(candidate)
        except (OSError, ValueError, KeyError):
            continue
    if not earlier:
        return ''
    previous = max(earlier, key=page_order)
    return '\n'.join(f"{r['source']} => {r['translation']}" for r in previous['regions'] if r['enabled'] and not is_excluded(previous, r) and not storage.translation_is_stale(r))


def folder_path(value):
    path = Path(value.strip().strip('"')).expanduser().resolve()
    if not path.is_dir():
        raise ValueError('폴더 경로를 찾을 수 없습니다. 파일이 아닌 폴더 경로를 입력하세요.')
    return path


def scan(value, recursive=True):
    root = folder_path(value)
    files = []
    for parent, directories, names in os.walk(root, followlinks=False):
        directories[:] = [name for name in directories
                          if not (Path(parent) / name).is_symlink() and not (Path(parent) / name).is_junction()]
        for name in names:
            path = Path(parent) / name
            if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp') and not path.is_symlink():
                files.append({'path': str(path), 'relative_path': path.relative_to(root).as_posix()})
                if len(files) > 5000:
                    raise ValueError('한 번에 최대 5,000페이지까지 추가할 수 있습니다. 하위 폴더를 나눠 추가해 주세요.')
        if not recursive:
            break
    return {'folder': str(root), 'files': sorted(files, key=lambda item: natural_key(item['relative_path']))}


def import_image(value, root_value, assert_available=None):
    root = folder_path(root_value)
    path = Path(value).expanduser().resolve()
    if not path.is_file() or not path.is_relative_to(root):
        raise ValueError('선택한 폴더 안의 이미지 파일만 추가할 수 있습니다.')
    if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
        raise ValueError('PNG, JPG, WEBP 이미지를 사용하세요.')
    if path.stat().st_size > config.MAX_UPLOAD:
        raise ValueError('이미지는 40MB 이하여야 합니다.')
    with path.open('rb') as stream:
        raw = stream.read(config.MAX_UPLOAD + 1)
    if len(raw) > config.MAX_UPLOAD:
        raise ValueError('이미지는 40MB 이하여야 합니다.')
    digest = hashlib.sha256(raw).hexdigest()
    key = os.path.normcase(str(path))
    with storage.STATE_LOCK:
        index_path = config.DATA / 'source-index.json'
        index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.exists() else {}
        entry = index.get(key)
        if entry and entry['sha256'] == digest:
            try:
                state = storage.load(entry['session_id'])
                if assert_available:
                    assert_available(state['id'])
                # The same file may be imported from a narrower chapter folder.
                state['folder_root'] = str(root)
                state['source_relative_path'] = path.relative_to(root).as_posix()
                folder_workspace.attach(state, raw)
                storage.save(state)
                return {'session_id': state['id'], 'reused': True}
            except FileNotFoundError:
                pass
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in ('PNG', 'JPEG', 'WEBP') or image.width * image.height > config.MAX_PIXELS:
                    raise ValueError('지원하는 이미지 형식과 4천만 픽셀 제한을 확인하세요.')
                image = ImageOps.exif_transpose(image)
                if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
                    rgba = image.convert('RGBA')
                    image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
                else:
                    image = image.convert('RGB')
                state = storage.create(image, path.name)
        state.update(source_path=str(path), source_sha256=digest, folder_root=str(root),
                     source_relative_path=path.relative_to(root).as_posix())
        folder_workspace.attach(state, raw)
        storage.save(state)
        index[key] = {'session_id': state['id'], 'sha256': digest}
        temporary = index_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(index, ensure_ascii=False), encoding='utf-8')
        temporary.replace(index_path)
        return {'session_id': state['id'], 'reused': False}
