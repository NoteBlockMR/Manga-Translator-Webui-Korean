"""Optional lossy analysis copies; source pixels and output dimensions stay intact."""
import io
from PIL import Image


PROFILES = {'original': (1., 0), 'jpg_light': (.85, 95), 'jpg_small': (.70, 90)}


def optimized_copy(image, profile='original'):
    if profile not in PROFILES:
        raise ValueError('지원하지 않는 분석 이미지 설정입니다.')
    scale, quality = PROFILES[profile]
    result = image.convert('RGB')
    if scale < 1:
        result = result.resize((max(1, round(result.width*scale)), max(1, round(result.height*scale))), Image.Resampling.LANCZOS)
    if quality:
        buffer = io.BytesIO()
        result.save(buffer, format='JPEG', quality=quality, optimize=True, subsampling=0)
        buffer.seek(0)
        result = Image.open(buffer)
        result.load()
    return result


def analysis_windows(width, height, tile_size=768, detailed=True):
    windows = [(0, 0, width, height)]
    if detailed and max(width, height) > 1800:
        step = max(64, round(tile_size*.8))
        xs = sorted(set(list(range(0, max(1, width-tile_size+1), step))+[max(0, width-tile_size)]))
        ys = sorted(set(list(range(0, max(1, height-tile_size+1), step))+[max(0, height-tile_size)]))
        windows += [(x, y, min(width, x+tile_size), min(height, y+tile_size)) for y in ys for x in xs]
    return windows
