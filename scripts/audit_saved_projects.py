"""Read-only audit of every saved project's images, coordinates and masks."""
import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from manga_translator import config
from manga_translator.color_text import distinct_ink
from manga_translator.effects import is_excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=config.DATA)
    parser.add_argument('--output', type=Path, default=ROOT/'results/saved_projects_audit.json')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.data.resolve()):
        raise ValueError('Audit reports must be outside the project data folder.')
    files = sorted(args.data.glob('*/project.json'))
    report = dict(read_only=True, total_projects=len(files), total_regions=0, verified_mask_files=0,
                  errors=[], findings=[], project_files_changed_during_audit=[])
    def record(kind, code, sid, rid=None):
        report[kind].append(dict(code=code, session_id=sid, region_id=rid))
    for number, path in enumerate(files, 1):
        raw = path.read_bytes()
        sid = path.parent.name
        try:
            state = json.loads(raw)
            size = (state['width'], state['height'])
            with Image.open(path.parent/'original.png') as image:
                if image.size != size:
                    record('errors', 'original_size_mismatch', sid)
                image.verify()
            regions = state['regions']
            report['total_regions'] += len(regions)
            ids = set()
            active = []
            for region in regions:
                rid = region.get('id', '')
                if not re.fullmatch('[0-9a-f]{12}', rid) or rid in ids:
                    record('errors', 'invalid_or_duplicate_region_id', sid, rid)
                    continue
                ids.add(rid)
                x, y, r, b = region['bbox']
                if not (0 <= x < r <= size[0] and 0 <= y < b <= size[1]):
                    record('errors', 'region_outside_image', sid, rid)
                    continue
                masks = {}
                for kind in ('bubble', 'ink'):
                    try:
                        with Image.open(path.parent/'regions'/f'{rid}_{kind}.png') as image:
                            if image.size != (r-x, b-y):
                                record('errors', kind+'_mask_size_mismatch', sid, rid)
                                continue
                            masks[kind] = np.array(image.convert('L')) > 0
                            report['verified_mask_files'] += 1
                    except Exception:
                        record('errors', kind+'_mask_unreadable', sid, rid)
                if 'ink' not in masks:
                    continue
                ink = masks['ink']
                if region.get('enabled', True) and not region.get('manual') and not region.get('duplicate_of'):
                    if np.count_nonzero(ink) < 8:
                        record('findings', 'empty_automatic_region', sid, rid)
                if region.get('translation') and region.get('translated_source', region.get('source', '')) != region.get('source', ''):
                    record('findings', 'translation_needs_review', sid, rid)
                if region.get('enabled', True) and not is_excluded(state, region) and not region.get('manual') and not region.get('ink_manual'):
                    area = int(np.count_nonzero(ink))
                    if area >= 8:
                        for other, other_ink, other_area in active:
                            if distinct_ink(region, other):
                                continue
                            ax, ay, ar, ab = other['bbox']
                            ix, iy, ir, ib = max(x, ax), max(y, ay), min(r, ar), min(b, ab)
                            if ir > ix and ib > iy:
                                shared = np.count_nonzero(ink[iy-y:ib-y, ix-x:ir-x] & other_ink[iy-ay:ib-ay, ix-ax:ir-ax])
                                if shared >= min(area, other_area)*.95:
                                    record('findings', 'overlapping_automatic_regions', sid, rid)
                                    break
                        active.append((region, ink, area))
        except Exception as exc:
            record('errors', type(exc).__name__, sid)
        if hashlib.sha256(raw).digest() != hashlib.sha256(path.read_bytes()).digest():
            report['project_files_changed_during_audit'].append(sid)
        if number % 50 == 0:
            print(f'Checked {number}/{len(files)} saved projects', flush=True)
    report['error_counts'] = dict(collections.Counter(row['code'] for row in report['errors']))
    report['finding_counts'] = dict(collections.Counter(row['code'] for row in report['findings']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key not in ('errors', 'findings')}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
