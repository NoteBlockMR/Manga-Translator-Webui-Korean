"""Read authored long horizontal / vertical text with a real selected OCR model."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from manga_translator import storage, pipeline, models, translation, exporting
from scripts.overlap_fixture import fixture_font
from scripts.audit_partial_overlap import fixture as partial_fixture, LINES


SENTENCES = ['青い空を見上げて歩きます。', '明日の朝は駅で待っています。',
             '山の向こうに小さな村があります。', '今日は図書館で本を読みます。',
             '川の水はとてもきれいです。', '赤いりんごを三つください。',
             '時計は九時を指しています。', '帰り道に友達と会いました。',
             '窓の外には大きな木があります。', '最後の文章まで読み取ります。',
             '白い雲がゆっくり流れています。', '午後から雨が降るかもしれません。',
             '机の上に新しい地図があります。', 'この道を進むと海に着きます。',
             '小さな鳥が元気に歌っています。', 'これで今日の説明を終わります。']


def normalized(text):
    return re.sub(r'\s+', '', text)


def long_fixture():
    image = Image.new('RGB', (850, 950), 'white')
    draw = ImageDraw.Draw(image)
    for index, sentence in enumerate(SENTENCES):
        draw.text((30, 20+index*55), sentence, font=fixture_font(36), fill='black')
    return image


def tight_fixture():
    image = Image.new('RGB', (240, 400), '#999999')
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((78, 5, 202, 380), radius=25, fill='white', outline='black', width=3)
    for x, text in [(140, 'ここにも沢山生命体が'), (116, '住んでるみたいだね')]:
        for row, char in enumerate(text):
            draw.text((x, 25+row*28), char, font=fixture_font(22), fill='black')
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/ocr_audit')
    parser.add_argument('--engine', choices=['ppocr_v6_gpu', 'ppocr_v6', 'manga_ocr'], default='ppocr_v6_gpu')
    parser.add_argument('--translate', action='store_true', help='Also run real Ollama translation and folder/ZIP export')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    storage.DATA = out/'work'
    storage.DATA.mkdir(exist_ok=True)
    results = []
    for case in ('long_horizontal', 'partial_vertical', 'tight_vertical'):
        if case == 'long_horizontal':
            image = long_fixture()
            boxes = [[10, 5, 840, 930]]
            body = np.full((950, 850), 255, np.uint8)
            expected = ''.join(SENTENCES)
            direction = 'horizontal'
        elif case == 'partial_vertical':
            image, truth, body, boxes = partial_fixture()
            expected = ''.join(LINES)
            direction = 'vertical'
        else:
            image = tight_fixture()
            boxes = [[85, 10, 195, 370]]
            body = np.full((400, 240), 255, np.uint8)
            expected = 'ここにも沢山生命体が住んでるみたいだね'
            direction = 'vertical'
        image.save(out/f'{case}_original.png')
        state = storage.create(image, f'{case}.png')
        before = hashlib.sha256((storage.directory(state['id'])/'original.png').read_bytes()).hexdigest()
        for x, y, r, b in boxes:
            storage.add_region(state, [x, y, r, b], body[y:b, x:r], text_direction=direction, ink_mode='dark_on_light')
        state['analysis_complete'] = True
        storage.save(state)
        req = SimpleNamespace(action='ocr', ocr_engine=args.engine, region_ids=None, exclude_effects=False)
        state = pipeline.process_page(state['id'], req, lambda text, *a: print(case, text, flush=True))
        active = [r for r in state['regions'] if not r.get('duplicate_of')]
        source = ''.join(r['source'] for r in active)
        row = dict(case=case, engine=args.engine, session_id=state['id'], source=source, expected=expected,
                   characters=len(normalized(source)), expected_characters=len(expected), exact_ocr=normalized(source) == expected,
                   active_regions=len(active), original_unchanged=before == hashlib.sha256((storage.directory(state['id'])/'original.png').read_bytes()).hexdigest())
        if args.engine == 'ppocr_v6_gpu':
            row['gpu_runtime'] = dict(models._ppocr_gpu.runtime)
        if args.translate:
            model = translation.available_models()['preferred']
            if not model:
                raise RuntimeError('Start Ollama before using --translate.')
            req.action = 'translate'
            req.model, req.only_missing, req.font_id = model, True, ''
            req.glossary, req.style, req.tone = '', '자연스러운 만화 대사', 'preserve'
            state = pipeline.process_page(state['id'], req, lambda text, *a: print(case, text, flush=True))
            row['translations'] = [r['translation'] for r in state['regions'] if not r.get('duplicate_of')]
            row['folder_saved'] = exporting.export_pages([state], str(out/f'{case}_folder'), 'folder')['saved']
            row['zip_saved'] = exporting.export_pages([state], str(out/f'{case}.zip'), 'zip', overwrite=True)['saved']
            row['output_size'] = list(Image.open(storage.output_path(state)).size)
            Image.open(storage.output_path(state)).save(out/f'{case}_translated.png')
        results.append(row)
        (out/'report.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(row, ensure_ascii=True), flush=True)
    models.unload()
    if not all(r['exact_ocr'] and r['original_unchanged'] and r['active_regions'] == 1 for r in results):
        raise SystemExit('OCR comparison failed. Inspect report.json.')


if __name__ == '__main__':
    main()
