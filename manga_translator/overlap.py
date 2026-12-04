"""Join partial views of the same physical glyphs without losing unique tails."""
import numpy as np
from .color_text import distinct_ink


def groups(regions, masks):
    parents = list(range(len(regions)))
    members = {index: [region] for index, region in enumerate(regions)}
    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    areas = [int(np.count_nonzero(mask)) for mask in masks]
    for i, first in enumerate(regions):
        x, y, r, b = first['bbox']
        for j in range(i):
            if distinct_ink(first, regions[j]):
                continue
            ax, ay, ar, ab = regions[j]['bbox']
            ix, iy, ir, ib = max(x, ax), max(y, ay), min(r, ar), min(b, ab)
            if ir <= ix or ib <= iy or min(areas[i], areas[j]) < 8:
                continue
            shared = np.count_nonzero((masks[i][iy-y:ib-y, ix-x:ir-x] > 0) &
                                      (masks[j][iy-ay:ib-ay, ix-ax:ir-ax] > 0))
            if shared >= max(8, min(areas[i], areas[j])*.5):
                ri, rj = root(i), root(j)
                if ri == rj or any(distinct_ink(a, b) for a in members[ri] for b in members[rj]):
                    continue
                parents[ri] = rj
                members[rj].extend(members.pop(ri))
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
    result = {'bbox': bbox, 'bubble': bubble, 'ink_override': ink, 'text_bbox': text_bbox,
            'text_direction': direction, 'detection_source': 'combined_text', 'refined': all(region.get('refined', False) for region in regions),
            'confidence': max(region.get('confidence', 0.) for region in regions),
            'ink_mode': regions[0].get('ink_mode', 'auto')}
    evidence = [r['vision_evidence'] for r in regions if r.get('vision_evidence')]
    if evidence:
        result['vision_evidence'] = next((e for e in evidence if e.get('recovered')), evidence[0])
    hinted = next((region for region in regions if region.get('text_color_hint')), None)
    if hinted is not None:
        result['text_color_hint'] = hinted['text_color_hint']
        result['ink_mode'] = hinted.get('ink_mode', result['ink_mode'])
    lines = [list(line) for region in regions for line in region.get('color_text_lines') or []]
    if lines:
        result['text_direction'] = 'horizontal'
        covered = np.zeros_like(ink, bool)
        merged_lines = []
        for line in sorted(lines, key=lambda box: (box[1], box[0])):
            for old in merged_lines:
                if min(old[3], line[3])-max(old[1], line[1]) >= min(old[3]-old[1], line[3]-line[1])*.5 and min(old[2], line[2]) > max(old[0], line[0]):
                    old[:] = [min(old[0], line[0]), min(old[1], line[1]), max(old[2], line[2]), max(old[3], line[3])]
                    break
            else:
                merged_lines.append(line)
        for lx, ly, lr, lb in merged_lines:
            covered[ly-y:lb-y, lx-x:lr-x] = True
        if not np.any((ink > 0) & ~covered):
            result['color_text_lines'] = merged_lines
    return result


def merge_detections(regions, rgb):
    from .storage import automatic_ink, limit_text_ink
    candidates = list(regions)
    masks = [region['ink_override'] if region.get('ink_override') is not None else limit_text_ink(automatic_ink(rgb[y:b, x:r], region['bubble'], region), region)
             for region in candidates for x, y, r, b in [region['bbox']]]
    removed, merged = set(), []
    for indices in groups(candidates, masks):
        members = [candidates[index] for index in indices]
        merged.append(combined(members, [masks[index] for index in indices]))
        removed.update(id(member) for member in members)
    return [region for region in regions if id(region) not in removed]+merged
