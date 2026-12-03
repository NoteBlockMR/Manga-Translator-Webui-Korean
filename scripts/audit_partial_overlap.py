"""Reproduce partially overlapping L-shaped captions and compare analysis copies."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.overlap_fixture import fixture_font
from manga_translator import storage, pipeline, models, translation, exporting


LINES = ['でも。', 'それで諦められるなら', '最初からこんな', '茨の道は選んでない']


def fixture():
    patch = Image.new('RGB', (240, 500), 'black')
    draw = ImageDraw.Draw(patch)
    polygon = [(88, 8), (230, 8), (230, 273), (135, 273), (135, 490), (8, 490), (8, 242), (88, 242)]
    draw.polygon(polygon, fill='white', outline='black', width=3)
    before = np.array(patch)
    font = fixture_font(20)
    for text, x, y, step in zip(LINES, [183, 125, 94, 35], [18, 30, 290, 270], [26, 23, 25, 23]):
        for row, char in enumerate(text):
            draw.text((x, y+row*step), char, font=font, fill='black')
    truth = (np.any(np.array(patch) != before, axis=2) & (np.array(patch)[:, :, 0] < 128)).astype(np.uint8)*255
    body = np.zeros((500, 240), np.uint8)
    cv2.fillPoly(body, [np.array(polygon, np.int32)], 255)
    body = cv2.erode(body, np.ones((5, 5), np.uint8))
    image = Image.new('RGB', (1000, 2000), 'black')
    image.paste(patch.resize((480, 1000), Image.Resampling.NEAREST), (240, 300))
    glyphs = np.zeros((2000, 1000), np.uint8)
    glyphs[300:1300, 240:720] = cv2.resize(truth, (480, 1000), interpolation=cv2.INTER_NEAREST)
    full_body = np.zeros_like(glyphs)
    full_body[300:1300, 240:720] = cv2.resize(body, (480, 1000), interpolation=cv2.INTER_NEAREST)
    boxes = [[416, 316, 700, 840], [256, 440, 700, 1280]]
    return image, glyphs > 0, full_body, boxes


def request(profile, model, tile=768):
    return SimpleNamespace(action='full', model=model, region_ids=None, only_missing=True, font_id='',
                           exclude_effects=False, glossary='', style='자연스러운 만화 대사', tone='preserve',
                           context_note='', analysis_profile=profile, tile_size=tile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT/'results/partial_overlap_audit'))
    parser.add_argument('--profiles', nargs='+', choices=['original', 'jpg_light', 'jpg_small'], default=['original', 'jpg_light', 'jpg_small'])
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    storage.DATA = out/'work'
    storage.DATA.mkdir(exist_ok=True)
    image, truth, body, boxes = fixture()
    image.save(out/'original.png')
    model = translation.available_models()['preferred']
    if not model:
        raise RuntimeError('Start Ollama with a translation model before the audit.')
    results = []
    for profile in args.profiles:
        fresh = models.detect(image, tile_size=768, analysis_profile=profile)
        fresh_state = storage.create(image, f'fresh_{profile}.png')
        for region in fresh:
            storage.add_region(fresh_state, **region)
        storage.refresh_duplicate_flags(fresh_state)
        coverage = np.zeros(truth.shape, np.int16)
        for region in fresh_state['regions']:
            if region.get('duplicate_of'):
                continue
            x, y, r, b = region['bbox']
            coverage[y:b, x:r] += (storage.mask(fresh_state, region, 'ink') > 0).astype(np.int16)
        state = storage.create(image, f'legacy_{profile}.png')
        original_hash = hashlib.sha256((storage.directory(state['id'])/'original.png').read_bytes()).hexdigest()
        parents = []
        for index, (x, y, r, b) in enumerate(boxes):
            region = storage.add_region(state, [x, y, r, b], body[y:b, x:r], ink_mode='dark_on_light', text_direction='vertical')
            region.update(source='保管する以前の原文', translation=f'기존 편집 {index+1}')
            parents.append(region['id'])
        state['analysis_complete'] = True
        storage.save(state)
        state = pipeline.process_page(state['id'], request(profile, model), lambda text, *a: print(profile, text, flush=True))
        active = [r for r in state['regions'] if not r.get('duplicate_of')]
        by_id = {r['id']: r for r in state['regions']}
        report = {'profile': profile, 'session_id': state['id'], 'active_regions': len(active),
                  'source': ''.join(r['source'] for r in active), 'expected_source': ''.join(LINES),
                  'fresh_missing_glyph_pixels': int(np.count_nonzero(truth & (coverage == 0))),
                  'fresh_duplicate_glyph_pixels': int(np.count_nonzero(truth & (coverage > 1))),
                  'old_edits_preserved': all(by_id[id]['translation'] == f'기존 편집 {i+1}' for i, id in enumerate(parents)),
                  'original_unchanged': original_hash == hashlib.sha256((storage.directory(state['id'])/'original.png').read_bytes()).hexdigest(),
                  'output_size': list(Image.open(storage.output_path(state)).size)}
        report['exact_ocr'] = ''.join(report['source'].split()) == ''.join(report['expected_source'].split())
        report['pass'] = (len(active) == 1 and report['exact_ocr'] and report['old_edits_preserved'] and report['original_unchanged'] and
                          report['output_size'] == [1000, 2000] and report['fresh_missing_glyph_pixels'] == report['fresh_duplicate_glyph_pixels'] == 0)
        Image.open(storage.output_path(state)).save(out/f'{profile}_translated.png')
        folder = exporting.export_pages([state], str(out/f'{profile}_folder'), 'folder')
        archive = exporting.export_pages([state], str(out/f'{profile}.zip'), 'zip', overwrite=True)
        report['saved_folder_pages'], report['saved_zip_pages'] = folder['saved'], archive['saved']
        results.append(report)
        (out/'report.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=True), flush=True)
        models.unload()
    if not all(row['pass'] for row in results):
        raise SystemExit('Some analysis settings lost or misread glyphs. Inspect report.json before choosing a default.')


if __name__ == '__main__':
    main()
