"""Read ZIP/CBZ image entries directly; never extract archive paths."""
import hashlib
import io
import json
import warnings
import zipfile
from pathlib import PurePosixPath
from PIL import Image, ImageOps
from . import config, storage
from .library import natural_key

MAX_ARCHIVE = 512 * 1024 * 1024
MAX_EXPANDED = 2 * 1024 * 1024 * 1024


def import_archive(stream, filename, assert_idle):
    stream.seek(0, 2)
    if stream.tell() > MAX_ARCHIVE:
        raise ValueError('CBZ·ZIP 파일은 512MB 이하로 올려 주세요.')
    stream.seek(0)
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024*1024), b''):
        digest.update(block)
    collection = 'archive:' + digest.hexdigest()
    stream.seek(0)
    imported, errors, reused = [], [], 0
    with zipfile.ZipFile(stream) as archive:
        entries = []
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename.replace('\\', '/'))
            if entry.is_dir() or path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
                continue
            if path.is_absolute() or '..' in path.parts or ':' in str(path) or str(path).startswith('__MACOSX/'):
                if not str(path).startswith('__MACOSX/'):
                    errors.append({'file': path.as_posix(), 'error': '지원하지 않는 압축 경로라 건너뛰었습니다.'})
                continue
            if entry.flag_bits & 1:
                raise ValueError('암호로 보호된 만화책은 지원하지 않습니다.')
            if entry.file_size > config.MAX_UPLOAD:
                raise ValueError(f'압축 안의 이미지가 40MB를 초과합니다: {path.name}')
            entries.append((entry, path.as_posix()))
        if not entries or len(entries) > 5000:
            raise ValueError('PNG·JPG·WEBP 페이지가 1~5,000장 들어 있는 만화책을 사용하세요.')
        if sum(entry.file_size for entry, _ in entries) > MAX_EXPANDED:
            raise ValueError('압축 해제 후 이미지 크기는 합계 2GB 이하여야 합니다.')
        entries.sort(key=lambda item: natural_key(item[1]))
        existing = {}
        with storage.STATE_LOCK:
            for path in config.DATA.glob('*/project.json'):
                try:
                    state = json.loads(path.read_text(encoding='utf-8'))
                    if state.get('collection_id') == collection:
                        existing[state.get('archive_entry')] = state['id']
                except (ValueError, OSError, KeyError):
                    continue
            for index, (entry, name) in enumerate(entries):
                # Distinguish duplicate names inside a ZIP without using paths
                # from the archive as filesystem destinations.
                key = f'{entry.header_offset}:{name}'
                if key in existing:
                    assert_idle(existing[key])
                    imported.append(existing[key])
                    reused += 1
                    continue
                try:
                    with archive.open(entry) as file:
                        raw = file.read(config.MAX_UPLOAD+1)
                    if len(raw) > config.MAX_UPLOAD:
                        raise ValueError('이미지 크기 제한을 초과했습니다.')
                    with warnings.catch_warnings():
                        warnings.simplefilter('error', Image.DecompressionBombWarning)
                        with Image.open(io.BytesIO(raw)) as image:
                            if image.format not in ('PNG', 'JPEG', 'WEBP') or image.width*image.height > config.MAX_PIXELS:
                                raise ValueError('이미지 형식 또는 4천만 픽셀 제한을 확인하세요.')
                            image = ImageOps.exif_transpose(image).convert('RGBA')
                            image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image).convert('RGB')
                            state = storage.create(image, PurePosixPath(name).name)
                    state.update(collection_id=collection, collection_name=PurePosixPath(filename.replace('\\', '/')).name,
                                 archive_entry=key, source_relative_path=name, archive_order=index)
                    storage.save(state)
                    imported.append(state['id'])
                except (OSError, ValueError, RuntimeError, NotImplementedError, zipfile.BadZipFile, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                    errors.append({'file': name, 'error': str(exc)})
    return {'session_ids': imported, 'collection_id': collection, 'reused': reused, 'errors': errors}
