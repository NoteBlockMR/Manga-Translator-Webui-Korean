"""Use closed, text-filled interiors to verify weak line detections."""
import cv2
import numpy as np

from .geometry import fill_holes, has_bubble_interior, safe_mask, dark_background
from .text_evidence import has_text_layout


def recover_enclosed_anchors(rgb, lines, existing):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    recovered = []
    for light in (True, False):
        binary = (gray >= 205 if light else gray <= 50).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        for index in range(1, count):
            x, y, w, h, area = map(int, stats[index])
            if min(w, h) < 35 or area < 800 or area/(w*h) < .5:
                continue
            if x == 0 or y == 0 or x+w == width or y+h == height:
                continue
            mask = fill_holes((labels[y:y+h, x:x+w] == index).astype(np.uint8)*255)
            support = []
            for line in lines:
                ax, ay, ar, ab = line['bbox']
                ix, iy, ir, ib = max(x, ax), max(y, ay), min(x+w, ar), min(y+h, ab)
                if ir > ix and ib > iy and np.count_nonzero(mask[iy-y:ib-y, ix-x:ir-x])/max(1, (ar-ax)*(ab-ay)) >= .9:
                    support.append(line)
            if not support or (len(support) < 2 and max(line['confidence'] for line in support) < .82):
                continue
            patch = rgb[y:y+h, x:x+w]
            if not has_bubble_interior(patch, mask) or not has_text_layout(patch, mask):
                continue
            # Existing masks already provide this evidence. Do not add copies.
            covered = False
            for other in existing+recovered:
                ax, ay, ar, ab = other['bbox']
                ix, iy, ir, ib = max(x, ax), max(y, ay), min(x+w, ar), min(y+h, ab)
                if ir <= ix or ib <= iy:
                    continue
                intersection = np.count_nonzero((mask[iy-y:ib-y, ix-x:ir-x] > 0) &
                                                (other['bubble'][iy-ay:ib-ay, ix-ax:ir-ax] > 0))
                if intersection >= np.count_nonzero(mask)*.8:
                    covered = True
                    break
            if not covered:
                recovered.append({'bbox': [x, y, x+w, y+h], 'bubble': mask,
                                  'confidence': 0., 'refined': True, 'detection_source': 'enclosed_text'})
    return recovered


def complete_anchor_columns(lines, rgb, anchors, split_columns):
    """Recover full column extents from a verified closed interior, not scores."""
    result = list(lines)
    for anchor in anchors:
        if anchor.get('detection_source') != 'enclosed_text':
            continue
        x, y, r, b = anchor['bbox']
        supported = []
        for line in result:
            ax, ay, ar, ab = line['bbox']
            ix, iy, ir, ib = max(x, ax), max(y, ay), min(r, ar), min(b, ab)
            if ir > ix and ib > iy and np.count_nonzero(anchor['bubble'][iy-y:ib-y, ix-x:ir-x])/max(1, (ar-ax)*(ab-ay)) >= .9:
                supported.append(line)
        vertical = [line for line in supported if line['bbox'][3]-line['bbox'][1] > (line['bbox'][2]-line['bbox'][0])*1.5]
        if len(vertical) < 2:
            continue
        patch = rgb[y:b, x:r].copy()
        safe = safe_mask(anchor['bubble'], 2)
        patch[safe == 0] = 0 if dark_background(patch, anchor['bubble']) else 255
        columns = split_columns([{'bbox': [0, 0, r-x, b-y], 'confidence': 0.}], patch, True)
        if len(columns) < 2:
            continue
        recovered = []
        for column in columns:
            ax, ay, ar, ab = column['bbox']
            if not has_text_layout(patch[ay:ab, ax:ar], np.full((ab-ay, ar-ax), 255, np.uint8)):
                continue
            recovered.append({**column, 'bbox': [x+ax, y+ay, x+ar, y+ab],
                              'detection_source': 'enclosed_text', 'text_direction': 'vertical'})
        if len(recovered) >= 2:
            supported_ids = {id(line) for line in supported}
            result = [line for line in result if id(line) not in supported_ids] + recovered
    return result
