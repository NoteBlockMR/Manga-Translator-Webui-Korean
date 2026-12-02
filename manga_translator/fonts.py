"""Registered system and user-provided fonts for Korean typesetting."""
import hashlib
import io
import os
from pathlib import Path

from PIL import ImageFont
from . import config

_registry = None


def registry(refresh=False):
    global _registry
    if _registry is None or refresh:
        custom = config.ROOT / 'fonts'
        custom.mkdir(exist_ok=True)
        locations = [(custom, '사용자 추가'), (Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts', 'Windows')]
        if os.environ.get('LOCALAPPDATA'):
            locations.append((Path(os.environ['LOCALAPPDATA']) / 'Microsoft/Windows/Fonts', 'Windows'))
        found = {}
        for folder, source in locations:
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in ('.ttf', '.otf', '.ttc') or not path.is_file():
                    continue
                try:
                    family, style = ImageFont.truetype(str(path), 16).getname()
                except (OSError, ValueError):
                    continue
                identity = hashlib.sha256(os.path.normcase(str(path.resolve())).encode()).hexdigest()[:24]
                found[identity] = {'id': identity, 'name': f'{family} · {style}', 'source': source, 'path': str(path)}
        _registry = found
    return _registry


def list_fonts(refresh=False):
    return [{k: item[k] for k in ('id', 'name', 'source')}
            for item in sorted(registry(refresh).values(), key=lambda item: (item['source'] != '사용자 추가', item['name']))]


def resolve_font(identity=''):
    if not identity:
        return config.font_path()
    font = registry().get(identity)
    if font is None:
        font = registry(refresh=True).get(identity)
    if font is None or not Path(font['path']).is_file():
        raise ValueError('선택한 폰트가 없습니다. 폰트를 다시 추가하거나 기본 폰트를 선택하세요.')
    return font['path']


def add_font(data, filename):
    suffix = Path(filename).suffix.lower()
    if suffix not in ('.ttf', '.otf', '.ttc'):
        raise ValueError('TTF, OTF, TTC 폰트 파일을 선택하세요.')
    ImageFont.truetype(io.BytesIO(data), 16).getname()
    folder = config.ROOT / 'fonts'
    folder.mkdir(exist_ok=True)
    path = folder / (hashlib.sha256(data).hexdigest() + suffix)
    if not path.exists():
        temporary = path.with_suffix(suffix + '.tmp')
        temporary.write_bytes(data)
        temporary.replace(path)
    items = registry(refresh=True)
    return next({k: font[k] for k in ('id', 'name', 'source')} for font in items.values() if font['path'] == str(path))
