"""Verify empty areas and long portrait / landscape text without user images."""
import json
import sys
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from manga_translator import storage, models
from scripts.overlap_fixture import fixture_font


def fixtures():
    for vertical in (False, True):
        size = (246, 912) if vertical else (921, 246)
        image = Image.new('RGB', size, 'white')
        draw = ImageDraw.Draw(image)
        if vertical:
            texts = ['この長い文章は最後の文字まで順番に読み取ります', 'ここにも沢山生命体が住んでるみたいだね']
            for column, text in enumerate(texts):
                for row, char in enumerate(text):
                    draw.text((158-column*70, 25+row*35), char, font=fixture_font(28), fill='black')
        else:
            texts = ['青い空を見上げて歩きます。明日の朝は駅で待っています。',
                     '山の向こうに小さな村があります。今日は図書館で本を読みます。',
                     '白い雲がゆっくり流れています。最後の文章まで読み取ります。']
            for row, text in enumerate(texts):
                draw.text((12, 15+row*72), text, font=fixture_font(26), fill='black')
        yield ('portrait' if vertical else 'landscape'), image, ''.join(texts)
        yield ('negative_portrait' if vertical else 'negative_landscape'), ImageOps.invert(image), ''.join(texts)
        yield ('empty_portrait' if vertical else 'empty_landscape'), Image.new('RGB', size, 'white'), ''
    empty = Image.new('RGB', (512, 512), 'white')
    d = ImageDraw.Draw(empty)
    d.ellipse((20, 20, 210, 450), outline='black', width=3)
    d.rounded_rectangle((250, 30, 475, 470), radius=45, outline='black', width=3)
    yield 'empty_balloons', empty, ''
    frames = Image.new('RGB', (921, 246), 'white')
    d = ImageDraw.Draw(frames)
    for row in range(4):
        for col in range(20):
            x, y = 15+col*43, 15+row*55
            d.rectangle((x, y, x+25, y+30), outline='black', width=2)
    yield 'empty_window_frames', frames, ''
    yield 'negative_window_frames', ImageOps.invert(frames), ''
    rays = Image.new('RGB', (600, 800), 'white')
    d = ImageDraw.Draw(rays)
    for angle in range(0, 360, 4):
        a = math.radians(angle)
        d.line((300+100*math.cos(a), 400+150*math.sin(a), 300+600*math.cos(a), 400+800*math.sin(a)), fill='black', width=2)
    yield 'empty_speed_lines', rays, ''
    stars = Image.new('RGB', (600, 800), '#080b22')
    d = ImageDraw.Draw(stars)
    random = np.random.default_rng(42)
    for x, y, radius in random.integers([0, 0, 1], [600, 800, 4], size=(160, 3)):
        d.ellipse((int(x-radius), int(y-radius), int(x+radius), int(y+radius)), fill='white')
    yield 'empty_star_field', stars, ''


def main():
    out = ROOT/'results/region_shapes'
    out.mkdir(parents=True, exist_ok=True)
    storage.DATA = out/'work'
    storage.DATA.mkdir(exist_ok=True)
    rows = []
    for name, image, expected in fixtures():
        print('Analyzing', name, image.size, flush=True)
        image.save(out/f'{name}.png')
        state = storage.create(image, name+'.png')
        for candidate in models.detect(image, detailed=False):
            storage.add_region(state, **candidate)
        storage.refresh_duplicate_flags(state)
        coverage = np.zeros((image.height, image.width), np.uint8)
        source = ''
        for region in state['regions']:
            if region.get('duplicate_of'):
                continue
            x, y, r, b = region['bbox']
            coverage[y:b, x:r] |= storage.mask(state, region, 'ink')
            groups = storage.ocr_crop_groups(state, region, 'ppocr_v6')
            source += models.read_ocr_groups(groups, 'ppocr_v6')
        values = np.array(image)[:, :, 0]
        glyphs = values > 135 if name.startswith('negative_') else values < 120
        missing = int(np.count_nonzero(glyphs & (coverage == 0))) if expected else 0
        row = dict(case=name, regions=len(state['regions']), missing_glyph_pixels=missing, source=source, expected=expected)
        row['exact_ocr'] = ''.join(source.split()) == ''.join(expected.split())
        row['pass'] = bool(state['regions']) and missing == 0 and row['exact_ocr'] if expected else not state['regions']
        rows.append(row)
        (out/'report.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(row, ensure_ascii=True), flush=True)
    models.unload()
    if not all(row['pass'] for row in rows):
        raise SystemExit('Region audit failed. Inspect results/region_shapes/report.json.')


if __name__ == '__main__':
    main()
