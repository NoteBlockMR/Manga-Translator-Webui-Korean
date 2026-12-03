"""Audit resumed duplicate regions, real repetition and corrected OCR text."""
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
from scripts.overlap_fixture import fixture_font
from manga_translator import storage, pipeline, translation, models
from manga_translator.geometry import safe_mask


SOURCES = ['赤いりんごを三つください。', '青い船は明日出発します。',
           '赤いりんごを三つください。', '時計は九時を指しています。']


def fixture():
    image = Image.new('RGB', (1000, 1000), 'white')
    draw = ImageDraw.Draw(image)
    font = fixture_font(40)
    boxes = []
    for index, text in enumerate(SOURCES):
        x, y = 15+(index % 2)*500, 15+(index//2)*500
        draw.rectangle((x, y, x+470, y+470), outline='black', width=4)
        for char_index, char in enumerate(text):
            column, row = divmod(char_index, 8)
            draw.text((x+330-column*85, y+30+row*49), char, font=font, fill='black')
        boxes.append([x+8, y+8, x+462, y+462])
    return image, boxes


def request(action, model, region_ids=None):
    return SimpleNamespace(action=action, model=model, region_ids=region_ids, only_missing=True,
                           font_id='', exclude_effects=False, glossary='', style='자연스러운 만화 대사',
                           tone='preserve', context_note='각 상자에는 별개의 대사가 있습니다. 옆 상자의 문장을 반복하지 마세요.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT/'results/translation_audit'))
    parser.add_argument('--model', default='')
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    storage.DATA = out/'work'
    storage.DATA.mkdir(exist_ok=True)
    model = args.model or translation.available_models()['preferred']
    if not model:
        raise RuntimeError('Start Ollama with a translation model before the audit.')
    image, boxes = fixture()
    image.save(out/'original.png')
    state = storage.create(image, 'legacy_duplicates.png')
    original_hash = hashlib.sha256((storage.directory(state['id'])/'original.png').read_bytes()).hexdigest()
    for box in boxes:
        x, y, r, b = box
        storage.add_region(state, box, np.full((b-y, r-x), 255, np.uint8), text_direction='vertical')
    # Reproduce an existing project with a duplicate region, not a fake model
    # response. The fifth record's original edits must survive suppression.
    x, y, r, b = boxes[0]
    duplicate = storage.add_region(state, boxes[0], np.full((b-y, r-x), 255, np.uint8), text_direction='vertical')
    duplicate.update(source=SOURCES[0], translation='보관할 중복 영역의 이전 편집 내용')
    state['regions'][3]['source'] = SOURCES[3].replace('九', '七')
    state['analysis_complete'] = True
    storage.save(state)
    calls = []
    real_translate = translation.translate
    def tracked(text, *pos, **kw):
        calls.append(text)
        return real_translate(text, *pos, **kw)
    translation.translate = tracked
    progress = lambda message, *args: print(message, flush=True)
    state = pipeline.process_page(state['id'], request('full', model), progress)
    first_calls = list(calls)
    first = [r['translation'] for r in state['regions']]
    before_correction = len(calls)
    clock_id = state['regions'][3]['id']
    state = pipeline.process_page(state['id'], request('ocr', model, [clock_id]), progress)
    stale = storage.translation_is_stale(state['regions'][3])
    state = pipeline.process_page(state['id'], request('render', model), progress)
    rendered = np.array(Image.open(storage.output_path(state)))
    x, y, r, b = boxes[3]
    stale_original_visible = np.array_equal(rendered[y:b, x:r], np.array(image)[y:b, x:r])
    state = pipeline.process_page(state['id'], request('translate', model), progress)
    final = [r['translation'] for r in state['regions']]
    rendered = np.array(Image.open(storage.output_path(state)))
    Image.fromarray(rendered).save(out/'translated.png')
    allowed = np.zeros(rendered.shape[:2], bool)
    for region in state['regions']:
        if region.get('duplicate_of'):
            continue
        x, y, r, b = region['bbox']
        allowed[y:b, x:r] |= safe_mask(storage.mask(state, region), region['margin']) > 0
    changed = np.any(rendered != np.array(image), axis=2)
    normalize = lambda text: re.sub(r'\s+', '', text)
    checks = {
        'initial_translation_calls_four': len(first_calls) == 4,
        'genuine_repetition_kept_twice': first_calls.count(SOURCES[0]) == 2,
        'duplicate_excluded': state['regions'][4].get('duplicate_of') == state['regions'][0]['id'],
        'duplicate_edits_preserved': final[4] == '보관할 중복 영역의 이전 편집 내용',
        'red_apple_targets': all('사과' in final[i] and re.search('빨|붉|적색', final[i]) for i in (0, 2)),
        'blue_boat_target': bool(re.search('파란|파랑|푸른|청색', final[1]) and ('배' in final[1] or '선박' in final[1])),
        'no_apple_leak_in_boat': '사과' not in final[1],
        'corrected_clock_source': normalize(state['regions'][3]['source']) == normalize(SOURCES[3]),
        'source_change_was_stale': stale,
        'stale_korean_not_rendered': stale_original_visible,
        'only_corrected_source_retranslated': calls[before_correction:] == [state['regions'][3]['source']],
        'other_translations_unchanged': first[:3] == final[:3],
        'clock_is_nine_not_seven': bool(re.search('아홉|9|구시', final[3])) and not re.search('일곱|7|칠시', final[3]),
        'outside_pixels_unchanged': not np.any(changed & ~allowed),
        'original_unchanged': original_hash == hashlib.sha256((storage.directory(state['id'])/'original.png').read_bytes()).hexdigest(),
    }
    report = {'checks': checks, 'session_id': state['id'], 'sources': [r['source'] for r in state['regions']],
              'translations_before': first, 'translations_after': final, 'translation_inputs': calls,
              'pass': all(bool(value) for value in checks.values())}
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(checks, ensure_ascii=True), flush=True)
    if not report['pass']:
        raise SystemExit('Translation audit failed; inspect report.json.')
    print('PASS: resumed duplicates, independent repetition, target scope and OCR corrections verified.', flush=True)


if __name__ == '__main__':
    main()
