"""Find white text blocks inside broad dark narration/burst backgrounds."""
import cv2
import numpy as np

from .geometry import dark_background, fill_holes


def _tile_candidates(rgb, offset):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    radius = max(2, min(5, round(min(height, width)/450)))
    dark = (gray < 90).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    components = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:80]
    result = []
    for component in components:
        bx, by, bw, bh, area = map(int, stats[component])
        if area < max(128, height*width*.00008) or min(bw, bh) < 18:
            continue
        crop = rgb[by:by+bh, bx:bx+bw]
        body = fill_holes((labels[by:by+bh, bx:bx+bw] == component).astype(np.uint8)*255)
        if not dark_background(crop, body):
            continue
        protected = cv2.erode(body, np.ones((3, 3), np.uint8))
        white = ((gray[by:by+bh, bx:bx+bw] >= 180) & (protected > 0)).astype(np.uint8)
        glyph_count, glyph_labels, glyph_stats, _ = cv2.connectedComponentsWithStats(white, 8)
        maximum = min(160, max(14, min(bw, bh)*.45))
        glyphs = []
        retained = np.zeros_like(white)
        for glyph in range(1, glyph_count):
            x, y, w, h, pixels = map(int, glyph_stats[glyph])
            if not (h >= 3 and w >= 1 and h <= maximum and w <= maximum*1.5):
                continue
            if not (2 <= pixels <= min(area*.05, maximum*maximum*.8)) or not .05 <= w/h <= 4:
                continue
            retained[y:y+h, x:x+w][glyph_labels[y:y+h, x:x+w] == glyph] = 255
            glyphs.append((x, y, w, h, pixels))
        if len(glyphs) < 5:
            continue
        char_height = max(5, float(np.percentile([g[3] for g in glyphs], 75)))
        join = max(5, min(49, round(char_height*1.4)))
        grouped = cv2.dilate(retained, np.ones((join, join), np.uint8))
        _, groups, _, _ = cv2.connectedComponentsWithStats(grouped, 8)
        members = {}
        for glyph in glyphs:
            x, y, w, h, _ = glyph
            ids = groups[y:y+h, x:x+w].ravel()
            ids = ids[ids > 0]
            if not len(ids):
                continue
            values, counts = np.unique(ids, return_counts=True)
            group = int(values[np.argmax(counts)])
            members.setdefault(group, []).append(glyph)
        for group in members.values():
            if len(group) < 5 or sum(g[4] for g in group) < 24:
                continue
            x1, y1 = min(g[0] for g in group), min(g[1] for g in group)
            x2, y2 = max(g[0]+g[2] for g in group), max(g[1]+g[3] for g in group)
            if max(x2-x1, y2-y1) < char_height*2.5:
                continue
            density = sum(g[4] for g in group)/max(1, (x2-x1)*(y2-y1))
            if not .015 <= density <= .45:
                continue
            pad = max(5, round(char_height*.7))
            x1, y1, x2, y2 = max(0, x1-pad), max(0, y1-pad), min(bw, x2+pad), min(bh, y2+pad)
            mask = body[y1:y2, x1:x2].copy()
            if np.count_nonzero(mask) < mask.size*.7:
                continue
            ox, oy = offset
            result.append({'bbox': [ox+bx+x1, oy+by+y1, ox+bx+x2, oy+by+y2],
                           'bubble': mask, 'confidence': 0., 'refined': False,
                           'detection_source': 'negative_text'})
    return result


def detect_negative_text(rgb, progress=lambda *args: None):
    height, width = rgb.shape[:2]
    if height*width <= 6_000_000:
        progress('검은 배경의 흰 글자 보완 감지', .4)
        return _tile_candidates(rgb, (0, 0))
    tile, step = 1536, 1280
    xs = sorted(set(range(0, max(1, width-tile+1), step)) | {max(0, width-tile)})
    ys = sorted(set(range(0, max(1, height-tile+1), step)) | {max(0, height-tile)})
    results = []
    for index, (y, x) in enumerate((y, x) for y in ys for x in xs):
        progress(f'흰 글자 보완 감지 {index+1}/{len(xs)*len(ys)}', .4)
        results.extend(_tile_candidates(rgb[y:y+tile, x:x+tile], (x, y)))
    return results


def coverage(a, b):
    ax, ay, ar, ab = a['bbox']
    bx, by, br, bb = b['bbox']
    x, y, right, bottom = max(ax, bx), max(ay, by), min(ar, br), min(ab, bb)
    if right <= x or bottom <= y:
        return 0.
    intersection = np.count_nonzero((a['bubble'][y-ay:bottom-ay, x-ax:right-ax] > 0) &
                                    (b['bubble'][y-by:bottom-by, x-bx:right-bx] > 0))
    return intersection/max(1, np.count_nonzero(a['bubble']))


def merge_negative_candidates(existing, supplements):
    kept = list(existing)
    for supplement in sorted(supplements, key=lambda item: -np.count_nonzero(item['bubble'])):
        if any(coverage(supplement, other) >= .9 for other in kept):
            continue
        # Replace a model's partial text selection when the supplement contains
        # it and also captures the rest of the coherent dark-background block.
        kept = [other for other in kept if coverage(other, supplement) < .85]
        kept.append(supplement)
    return kept
