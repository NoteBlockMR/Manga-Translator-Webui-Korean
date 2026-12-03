"""Export current rendered pages to a chosen folder or ZIP without retranslation."""
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from . import storage, library


def relative_name(state):
    raw = str(state.get('source_relative_path') or state['filename']).replace('\\', '/')
    path = PurePosixPath(raw)
    if path.is_absolute() or '..' in path.parts:
        path = PurePosixPath(str(state['filename']).replace('\\', '/')).name
        path = PurePosixPath(path)
    parts = []
    for part in path.parts:
        part = re.sub(r'[<>:"|?*\x00-\x1f]', '_', part).rstrip(' .') or 'page'
        if re.fullmatch(r'CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]', part.split('.')[0], re.I):
            part = '_'+part
        parts.append(part)
    clean = PurePosixPath(*parts) if parts else PurePosixPath('page')
    return clean.with_name(clean.stem+'_ko.png').as_posix()


def unique_name(name, used):
    candidate, number = name, 2
    path = PurePosixPath(name)
    while candidate.casefold() in used:
        candidate = str(path.with_name(f'{path.stem}_{number}{path.suffix}'))
        number += 1
    used.add(candidate.casefold())
    return candidate


def copy_unique(source, root, relative):
    candidate = Path(relative)
    number = 2
    while True:
        target = (root/candidate).resolve()
        if not target.is_relative_to(root):
            raise ValueError('선택한 저장 폴더 밖으로 내보낼 수 없습니다.')
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            output = target.open('xb')
        except FileExistsError:
            path = Path(relative)
            candidate = path.with_name(f'{path.stem}_{number}{path.suffix}')
            number += 1
            continue
        try:
            with output:
                if hasattr(source, 'read'):
                    shutil.copyfileobj(source, output)
                else:
                    with Path(source).open('rb') as input_file:
                        shutil.copyfileobj(input_file, output)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        return target


def export_pages(states, destination, kind, overwrite=False):
    states = sorted(states, key=library.page_order)
    ready = [state for state in states if storage.output_current(state)]
    skipped = [{'file': state.get('source_relative_path', state['filename']),
                'reason': '최신 번역 결과가 없거나 원문 수정 후 재번역이 필요합니다.'}
               for state in states if not storage.output_current(state)]
    if not ready:
        raise ValueError('저장할 최신 번역 결과가 없습니다. 번역 또는 미리보기를 갱신하세요.')
    target = Path(destination).expanduser().resolve()
    used = set()
    entries = [(state, unique_name(relative_name(state), used)) for state in ready]
    summary = {'saved': len(entries), 'skipped': skipped, 'files': [name for _, name in entries]}
    if kind == 'folder':
        target.mkdir(parents=True, exist_ok=True)
        saved = [copy_unique(storage.output_path(state), target, name).relative_to(target).as_posix() for state, name in entries]
        summary['files'] = saved
        copy_unique(io.BytesIO(json.dumps(summary, ensure_ascii=False, indent=2).encode('utf-8')), target, '_summary.json')
    elif kind == 'zip':
        if target.suffix.lower() != '.zip':
            raise ValueError('ZIP 저장 파일의 확장자는 .zip이어야 합니다.')
        if target.exists() and not overwrite:
            raise ValueError('같은 이름의 ZIP이 있습니다. 다른 이름을 선택하세요.')
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, filename = tempfile.mkstemp(prefix='.manga-export-', suffix='.zip', dir=target.parent)
        os.close(fd)
        temporary = Path(filename)
        try:
            with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
                for state, name in entries:
                    archive.write(storage.output_path(state), name)
                archive.writestr('_summary.json', json.dumps(summary, ensure_ascii=False, indent=2))
            if overwrite:
                os.replace(temporary, target)
            else:
                output = target.open('xb')
                try:
                    with output, temporary.open('rb') as input_file:
                        shutil.copyfileobj(input_file, output)
                except Exception:
                    target.unlink(missing_ok=True)
                    raise
        finally:
            temporary.unlink(missing_ok=True)
    else:
        raise ValueError('지원하지 않는 저장 형식입니다.')
    return {'path': str(target), **summary}
