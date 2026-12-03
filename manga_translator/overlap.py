"""Join partial views of the same physical glyphs without losing unique tails."""
import numpy as np


def groups(regions, masks):
    parents = list(range(len(regions)))
    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    areas = [int(np.count_nonzero(mask)) for mask in masks]
    for i, first in enumerate(regions):
        x, y, r, b = first['bbox']
        for j in range(i):
            ax, ay, ar, ab = regions[j]['bbox']
            ix, iy, ir, ib = max(x, ax), max(y, ay), min(r, ar), min(b, ab)
            if ir <= ix or ib <= iy or min(areas[i], areas[j]) < 8:
                continue
            shared = np.count_nonzero((masks[i][iy-y:ib-y, ix-x:ir-x] > 0) &
                                      (masks[j][iy-ay:ib-ay, ix-ax:ir-ax] > 0))
            if shared >= max(8, min(areas[i], areas[j])*.5):
                parents[root(i)] = root(j)
    result = {}
    for index in range(len(regions)):
        result.setdefault(root(index), []).append(index)
    return [indices for indices in result.values() if len(indices) > 1]


def combined(regions, masks):
    bbox = [min(r['bbox'][0] for r in regions), min(r['bbox'][1] for r in regions),
            max(r['bbox'][2] for r in regions), max(r['bbox'][3] for r in regions)]
    x, y, right, bottom = bbox
    bubble = np.zeros((bottom-y, right-x), np.uint8)
    ink = np.zeros_like(bubble)
    for region, mask in zip(regions, masks):
        ax, ay, ar, ab = region['bbox']
        bubble[ay-y:ab-y, ax-x:ar-x] |= region['bubble']
        ink[ay-y:ab-y, ax-x:ar-x] |= mask.astype(np.uint8)*255 if mask.dtype == bool else mask
    boxes = [region.get('text_bbox') or region['bbox'] for region in regions]
    text_bbox = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    directions = {region.get('text_direction') for region in regions}
    direction = 'vertical' if directions <= {'vertical', None, ''} and 'vertical' in directions else ('horizontal' if directions == {'horizontal'} else '')
    return {'bbox': bbox, 'bubble': bubble, 'ink_override': ink, 'text_bbox': text_bbox,
            'text_direction': direction, 'detection_source': 'combined_text', 'refined': all(region.get('refined', False) for region in regions),
            'confidence': max(region.get('confidence', 0.) for region in regions),
            'ink_mode': regions[0].get('ink_mode', 'auto')}


def merge_detections(regions, rgb):
    from .storage import automatic_ink, limit_text_ink
    candidates = [region for region in regions if not region.get('text_color_hint') and region.get('detection_source') != 'outlined_text']
    masks = [limit_text_ink(automatic_ink(rgb[y:b, x:r], region['bubble'], region), region)
             for region in candidates for x, y, r, b in [region['bbox']]]
    removed, merged = set(), []
    for indices in groups(candidates, masks):
        members = [candidates[index] for index in indices]
        merged.append(combined(members, [masks[index] for index in indices]))
        removed.update(id(member) for member in members)
    return [region for region in regions if id(region) not in removed]+merged
