"""Measure local vision verification, recovery and observed GPU memory."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from manga_translator import vision_assist as vision
from manga_translator.gpu_memory import MemoryTrace
from scripts.overlap_fixture import fixture_font, vertical_paragraph
from scripts.audit_small_caption import fixture as dense_caption


def fixtures():
    image = Image.new('RGB', (512, 640), '#d9e0e7')
    draw = ImageDraw.Draw(image)
    draw.ellipse((70, 40, 442, 570), fill='#faf7f2', outline='black', width=3)
    draw.polygon([(70, 250), (70, 40), (420, 40), (445, 260), (340, 150), (265, 280), (180, 150)], fill='#22212a')
    for x in (160, 340):
        draw.ellipse((x-42, 300, x+42, 335), outline='black', width=3)
        draw.ellipse((x-12, 303, x+12, 330), fill='black')
    draw.arc((160, 420, 350, 490), 10, 170, fill='black', width=3)
    yield 'face', image, False
    image = Image.new('RGB', (512, 640), 'white')
    draw = ImageDraw.Draw(image)
    for y in range(30, 600, 65):
        for x in range(30, 480, 65):
            draw.rectangle((x, y, x+35, y+42), outline='black', width=3)
    yield 'windows', image, False
    image = Image.new('RGB', (512, 640), 'white')
    draw = ImageDraw.Draw(image)
    for degrees in range(0, 360, 5):
        angle = math.radians(degrees)
        draw.line((256+110*math.cos(angle), 320+150*math.sin(angle),
                   256+600*math.cos(angle), 320+700*math.sin(angle)), fill='black', width=2)
    yield 'rays', image, False
    yield 'dense', dense_caption(), True
    yield 'vertical', vertical_paragraph()[0], True
    image = Image.new('RGB', (512, 640), '#748298')
    draw = ImageDraw.Draw(image)
    draw.ellipse((250, 130, 500, 550), fill='#a9b4ca', outline='#263041', width=4)
    for row, char in enumerate('明日はみんなで歩こう'):
        draw.text((45, 20+row*48), char, font=fixture_font(35), fill='#ef68b5', stroke_width=1, stroke_fill='white')
    yield 'outside_pink', image, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=vision.DEFAULT_MODEL)
    parser.add_argument('--case', default='all')
    parser.add_argument('--context', type=int, default=4096, choices=[4096, 8192])
    parser.add_argument('--output', type=Path, default=ROOT/'results/vision_assist')
    parser.add_argument('--image', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [('supplied', Image.open(args.image).convert('RGB'), True)] if args.image else list(fixtures())
    report = dict(model=args.model, context=args.context, image_max_edge=1024, cases=[])
    with MemoryTrace(args.model) as memory:
        try:
            for name, image, expected in cases:
                if args.case not in ('all', name):
                    continue
                print('Checking', name, image.size, flush=True)
                start = time.monotonic()
                image.save(args.output/f'{name}.png')
                row = dict(case=name, expected_text=expected)
                try:
                    verdict = vision.verify(image, args.model, args.context)
                    row['verdict'] = verdict.model_dump()
                    found = vision.ask(image, vision.DISCOVER_PROMPT, vision.Discoveries, args.model, args.context)
                    row.update(verdict=verdict.model_dump(), discovered=found.model_dump())
                    row['pass'] = ((verdict.verdict == 'text') == expected and found.status == 'ok'
                                   and bool(found.regions) == expected)
                except Exception as exc:
                    row.update(error=str(exc), **{'pass': False})
                row['seconds'] = round(time.monotonic()-start, 2)
                report['cases'].append(row)
                print(name, 'pass=', row['pass'], 'seconds=', row['seconds'], row.get('error', ''), flush=True)
                (args.output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        finally:
            import httpx
            with httpx.Client(timeout=2, trust_env=False) as client:
                memory.model_sample(client)
    report['unload_error'] = vision.unload(args.model)
    report['memory'] = memory.after_release()
    (args.output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['memory'], ensure_ascii=True), flush=True)
    if not all(row['pass'] for row in report['cases']):
        raise SystemExit('Some vision cases failed; inspect report.json before enabling this model.')


if __name__ == '__main__':
    main()
