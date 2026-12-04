"""Inspect dense mixed-colour captions without changing the supplied image."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from manga_translator import models, storage
from scripts.overlap_fixture import fixture_font


def fixture():
    image = Image.new('RGB', (420, 894), '#b9cfdb')
    draw = ImageDraw.Draw(image)
    paragraphs = [(36, 24, '#ef468d', ['今日はみんなで町へ', '行こう！']),
                  (36, 120, '#181818', ['山の向こうに村があります。']*9+['明日また会おう。']),
                  (36, 456, '#ef468d', ['静かな森を歩いて帰ります。']*4),
                  (36, 612, '#181818', ['朝の光が窓から差します。']*7+['またね。'])]
    for x, y, color, lines in paragraphs:
        font = fixture_font(27 if color == '#181818' else 24)
        for row, text in enumerate(lines):
            draw.text((x, y+31*row), text, font=font, fill=color,
                      stroke_width=0 if color == '#181818' else 1, stroke_fill=color)
    return image.resize((140, 298), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--engine', default='ppocr_v6_gpu', choices=['ppocr_v6', 'ppocr_v6_gpu', 'manga_ocr'])
    parser.add_argument('--output', type=Path, default=ROOT/'results/small_caption')
    parser.add_argument('--expected-regions', type=int)
    parser.add_argument('--expected-lines', help='Comma-separated line counts in reading order')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    storage.DATA = args.output/'work'
    storage.DATA.mkdir(exist_ok=True)
    image = Image.open(args.image).convert('RGB') if args.image else fixture()
    state = storage.create(image, 'small_caption.png')
    marked = image.resize((image.width*4, image.height*4), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(marked)
    rows = []
    storage.replace_detected(state, models.detect(image))
    for region in state['regions']:
        row = dict(bbox=region['bbox'], text_bbox=region.get('text_bbox'),
                   detection_source=region.get('detection_source'),
                   lines=region.get('color_text_lines') or [])
        row['ocr'] = models.read_ocr_groups(storage.ocr_crop_groups(state, region, args.engine), args.engine)
        region['source'] = row['ocr']
        region['ocr_engine'] = args.engine
        rows.append(row)
        draw.rectangle([v*4 for v in region['bbox']], outline='#1757ef', width=2)
        for line in row['lines']:
            draw.rectangle([v*4 for v in line], outline='#12aa39', width=1)
        print(json.dumps(row, ensure_ascii=True), flush=True)
    image.save(args.output/'input.png')
    marked.save(args.output/'detected.png')
    (args.output/'report.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    state['analysis_complete'] = True
    state['revision'] += 1
    storage.save(state)
    models.unload()
    if args.expected_regions is not None and len(rows) != args.expected_regions:
        raise SystemExit(f'Expected {args.expected_regions} regions, found {len(rows)}.')
    if args.expected_lines:
        expected = [int(value) for value in args.expected_lines.split(',')]
        actual = [len(row['lines']) for row in rows]
        if actual != expected:
            raise SystemExit(f'Expected line counts {expected}, found {actual}.')


if __name__ == '__main__':
    main()
