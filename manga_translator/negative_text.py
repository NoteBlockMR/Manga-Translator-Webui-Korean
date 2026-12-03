"""Find aligned white glyphs with dark surrounds independently of balloon edges."""
import cv2
import numpy as np
from .text_evidence import aligned_glyphs


def _tile_candidates(rgb, offset):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    white = (gray >= 185).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    maximum = min(160, max(16, min(height, width)*.16))
    glyphs = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if h < 3 or w < 1 or area < 3 or max(w, h) > maximum or not .08 <= w/h <= 4:
            continue
        if not .04 <= area/(w*h) <= .86:
            continue
        pad = max(3, round(max(w, h)*.6))
        surround = gray[max(0, y-pad):min(height, y+h+pad), max(0, x-pad):min(width, x+w+pad)]
        if np.mean(surround < 110) < .68:
            continue
        glyphs.append((index, x, y, w, h))
    result = []
    for scale in (4, 8, 16, 32, 64):
        selected = [g for g in glyphs if scale*.7 <= max(g[3], g[4]) <= scale*2.5]
        if len(selected) < 5:
            continue
        retained = np.zeros_like(white)
        for index, x, y, w, h in selected:
            roi = retained[y:y+h, x:x+w]
            roi[labels[y:y+h, x:x+w] == index] = 255
        join = max(3, min(97, round(scale*1.5)))
        grouped = cv2.dilate(retained, np.ones((join, join), np.uint8))
        group_count, groups, group_stats, _ = cv2.connectedComponentsWithStats(grouped, 8)
        for group in range(1, group_count):
            x, y, w, h, _ = map(int, group_stats[group])
            ink = retained[y:y+h, x:x+w].copy()
            ink[groups[y:y+h, x:x+w] != group] = 0
            if not aligned_glyphs(ink, minimum=3):
                continue
            yy, xx = np.nonzero(ink)
            if len(xx) < 30:
                continue
            pad = max(5, round(scale*.55))
            x1, y1 = max(0, x+int(xx.min())-pad), max(0, y+int(yy.min())-pad)
            x2, y2 = min(width, x+int(xx.max())+pad+1), min(height, y+int(yy.max())+pad+1)
            patch = gray[y1:y2, x1:x2]
            if np.mean(patch < 110) < .65 or np.mean(patch >= 185) > .3:
                continue
            ox, oy = offset
            result.append({'bbox': [ox+x1, oy+y1, ox+x2, oy+y2],
                           'bubble': np.full(patch.shape, 255, np.uint8),
                           'confidence': 0., 'refined': False, 'detection_source': 'negative_text',
                           'ink_mode': 'light_on_dark'})
    return result


def detect_negative_text(rgb, progress=lambda *args: None):
    height, width = rgb.shape[:2]
    tile, step = 1536, 1280
    xs = sorted(set(range(0, max(1, width-tile+1), step)) | {max(0, width-tile)})
    ys = sorted(set(range(0, max(1, height-tile+1), step)) | {max(0, height-tile)})
    results = []
    for index, (y, x) in enumerate((y, x) for y in ys for x in xs):
        progress(f'흰 글자 배열 보완 감지 {index+1}/{len(xs)*len(ys)}', .4)
        results.extend(_tile_candidates(rgb[y:y+tile, x:x+tile], (x, y)))
    return merge_negative_candidates([], results)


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
        if any(coverage(supplement, other) >= .85 for other in kept):
            continue
        kept = [other for other in kept if coverage(other, supplement) < .85]
        kept.append(supplement)
    return kept
