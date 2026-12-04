"""Run production detection on every distinct saved original, read-only."""
import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from manga_translator import config, models, storage
from manga_translator.color_text import distinct_ink


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=config.DATA)
    parser.add_argument('--output', type=Path, default=ROOT/'results/full_detection_audit.json')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(args.data.resolve()):
        raise ValueError('Audit reports must be outside the project data folder.')
    output.parent.mkdir(parents=True, exist_ok=True)
    index = {}
    for project in sorted(args.data.glob('*/project.json')):
        path = project.parent/'original.png'
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        index.setdefault(digest, []).append(project.parent.name)
    source = ''.join((ROOT/'manga_translator'/name).read_text(encoding='utf-8') for name in
        ['models.py', 'text_regions.py', 'dark_text.py', 'caption_rows.py', 'enclosed_text.py', 'text_evidence.py', 'color_text.py', 'outlined_text.py', 'overlap.py', 'image_analysis.py'])
    source += inspect.getsource(storage.automatic_ink)+inspect.getsource(storage.limit_text_ink)
    signature = hashlib.sha256(source.encode()).hexdigest()
    report = json.loads(output.read_text(encoding='utf-8')) if output.exists() else {}
    if report.get('code_sha256') != signature:
        report = dict(code_sha256=signature, read_only=True, total_unique_images=len(index), items=[])
    report['scope'] = dict(mode='detection_only', ocr_ground_truth_comparison=False,
                           full_translation_run=False, zero_regions_do_not_prove_absence_of_text=True)
    report['total_unique_images'] = len(index)
    report['items'] = [dict(row, session_ids=index[row['sha256']]) for row in report['items'] if row['sha256'] in index]
    completed = {row['sha256'] for row in report['items']}
    for number, (digest, ids) in enumerate(index.items(), 1):
        if digest in completed:
            continue
        start = time.monotonic()
        row = dict(sha256=digest, session_ids=ids, errors=[])
        try:
            path = args.data/ids[0]/'original.png'
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise RuntimeError('Original image changed since indexing')
            with Image.open(path) as original:
                image = original.convert('RGB')
            row['size'] = list(image.size)
            rgb = np.array(image)
            regions = models.detect(image)
            row['regions'] = len(regions)
            masks = []
            for region in regions:
                x, y, r, b = region['bbox']
                if not (0 <= x < r <= image.width and 0 <= y < b <= image.height):
                    row['errors'].append('region_outside_original')
                    continue
                if region['bubble'].shape != (b-y, r-x):
                    row['errors'].append('mask_shape_mismatch')
                    continue
                ink = region.get('ink_override')
                if ink is None:
                    ink = storage.limit_text_ink(storage.automatic_ink(rgb[y:b, x:r], region['bubble'], region), region)
                area = int(np.count_nonzero(ink))
                if area < 8:
                    row['errors'].append('empty_automatic_region')
                for other, other_ink, other_area in masks:
                    if distinct_ink(region, other):
                        continue
                    ax, ay, ar, ab = other['bbox']
                    ix, iy, ir, ib = max(x, ax), max(y, ay), min(r, ar), min(b, ab)
                    if ir > ix and ib > iy:
                        shared = np.count_nonzero((ink[iy-y:ib-y, ix-x:ir-x] > 0) & (other_ink[iy-ay:ib-ay, ix-ax:ir-ax] > 0))
                        if shared >= max(8, min(area, other_area)*.95):
                            row['errors'].append('duplicate_physical_ink')
                masks.append((region, ink, area))
            row['errors'] = sorted(set(row['errors']))
        except Exception as exc:
            row['errors'].append(type(exc).__name__+': '+str(exc))
            models.unload()
        row['seconds'] = round(time.monotonic()-start, 2)
        report['items'].append(row)
        report['completed'] = len(report['items'])
        report['images_with_errors'] = sum(bool(item['errors']) for item in report['items'])
        report['images_without_regions'] = sum(item.get('regions') == 0 for item in report['items'])
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'{number}/{len(index)}: regions={row.get("regions", "error")}, errors={row["errors"]}, {row["seconds"]}s', flush=True)
    models.unload()
    report['completed'] = len(report['items'])
    report['images_with_errors'] = sum(bool(item['errors']) for item in report['items'])
    report['images_without_regions'] = sum(item.get('regions') == 0 for item in report['items'])
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Finished {len(report["items"])}/{len(index)} unique originals. '
          'This checks detection structure, not semantic OCR/translation accuracy.', flush=True)
    if report['images_with_errors']:
        raise SystemExit(f'Detection audit found errors in {report["images_with_errors"]} images. See {output}.')


if __name__ == '__main__':
    main()
