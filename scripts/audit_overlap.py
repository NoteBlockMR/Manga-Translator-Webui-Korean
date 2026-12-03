"""Run real detection/OCR/Ollama/render on authored, known Japanese fixtures."""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.overlap_fixture import vertical_paragraph, COLUMNS
from manga_translator import pipeline, storage, models, translation
from manga_translator.geometry import safe_mask
from manga_translator.original_colors import source_colors


def normalized(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def request(action, separate, model, engine='manga_ocr'):
    return SimpleNamespace(action=action, confidence=.3, size=1024, detailed=True,
                           negative_text=True, separate_vertical_lines=separate, region_ids=None,
                           exclude_effects=False, font_id='', model=model, only_missing=False,
                           glossary='', style='자연스러운 만화 대사', tone='preserve', context_note='', ocr_engine=engine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(ROOT/'results/overlap_audit'))
    parser.add_argument('--model', default='')
    parser.add_argument('--skip-translation', action='store_true')
    parser.add_argument('--engine', choices=['ppocr_v6_gpu', 'ppocr_v6', 'manga_ocr'], default='manga_ocr')
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    storage.DATA = out/'work'
    storage.DATA.mkdir(exist_ok=True)
    model = args.model or (translation.available_models()['preferred'] if not args.skip_translation else '')
    if not args.skip_translation and not model:
        raise RuntimeError('Start Ollama with a translation model before the audit.')
    results = []
    expected = normalized(''.join(COLUMNS))
    for negative, separate in [(False, False), (True, False), (False, True), (True, True)]:
        tag = f'{"negative" if negative else "positive"}_{"columns" if separate else "paragraph"}'
        image, boxes = vertical_paragraph(negative)
        image.save(out/f'{tag}_original.png')
        state = storage.create(image, tag+'.png')
        original_hash = hashlib.sha256((storage.directory(state['id'])/'original.png').read_bytes()).hexdigest()
        state = pipeline.process_page(state['id'], request('analyze', separate, model, args.engine),
                                      lambda message, *rest: print(tag, message, flush=True))
        pixels = np.array(image)
        truth = np.zeros(pixels.shape[:2], bool)
        for x, y, r, b in boxes:
            truth[y:b, x:r] = pixels[y:b, x:r, 0] > 128 if negative else pixels[y:b, x:r, 0] < 128
        coverage = np.zeros(truth.shape, np.int16)
        allowed = np.zeros(truth.shape, bool)
        color_modes = []
        marked = image.copy()
        draw = ImageDraw.Draw(marked)
        for region in state['regions']:
            x, y, r, b = region['bbox']
            coverage[y:b, x:r] += (storage.mask(state, region, 'ink') > 0).astype(np.int16)
            allowed[y:b, x:r] |= safe_mask(storage.mask(state, region), region['margin']) > 0
            color_modes.append(source_colors(pixels[y:b, x:r], storage.mask(state, region), storage.mask(state, region, 'ink'))['mode'])
            draw.rectangle(region['bbox'], outline='red', width=2)
        marked.save(out/f'{tag}_detected.png')
        source = ''.join(region['source'] for region in state['regions'])
        entry = {'case': tag, 'session_id': state['id'], 'regions': len(state['regions']),
                 'expected_regions': 5 if separate else 1, 'source': source, 'expected_source': ''.join(COLUMNS),
                 'exact_ocr': normalized(source) == expected,
                 'missing_glyph_pixels': int(np.count_nonzero(truth & (coverage == 0))),
                 'duplicate_glyph_pixels': int(np.count_nonzero(truth & (coverage > 1)))}
        entry['source_color_modes'] = color_modes
        if not args.skip_translation:
            models.unload()
            state = pipeline.process_page(state['id'], request('translate', separate, model, args.engine),
                                          lambda message, *rest: print(tag, message, flush=True))
            rendered = np.array(Image.open(storage.output_path(state)))
            Image.fromarray(rendered).save(out/f'{tag}_translated.png')
            changed = np.any(pixels != rendered, axis=2)
            entry.update(outside_changed_pixels=int(np.count_nonzero(changed & ~allowed)),
                         translated_regions=sum(bool(re.search('[가-힣]', r['translation'])) for r in state['regions']),
                         warnings=[r['warning'] for r in state['regions']],
                         translations=[r['translation'] for r in state['regions']],
                         output_current=state['output_revision'] == state['revision'])
            if separate:
                entry['neighbour_predicate_not_repeated'] = '즐기' not in state['regions'][3]['translation']
        entry['original_unchanged'] = original_hash == hashlib.sha256((storage.directory(state['id'])/'original.png').read_bytes()).hexdigest()
        entry['pass'] = (entry['regions'] == entry['expected_regions'] and entry['exact_ocr'] and
                         entry['missing_glyph_pixels'] == entry['duplicate_glyph_pixels'] == 0 and entry['original_unchanged'] and all(mode == 'solid' for mode in color_modes))
        if not args.skip_translation:
            entry['pass'] &= (entry['outside_changed_pixels'] == 0 and entry['output_current'] and
                              entry['translated_regions'] == entry['regions'] and
                              all(warning in ('', '원본 단색 추정') for warning in entry['warnings']))
            if separate:
                entry['pass'] &= entry['neighbour_predicate_not_repeated']
        results.append(entry)
        (out/'report.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(entry, ensure_ascii=True), flush=True)
        models.unload()
    if not all(result['pass'] for result in results):
        raise SystemExit('Audit failed; inspect report.json and generated images.')
    print('PASS: every authored glyph covered once; exact OCR; all requested stages verified.', flush=True)


if __name__ == '__main__':
    main()
