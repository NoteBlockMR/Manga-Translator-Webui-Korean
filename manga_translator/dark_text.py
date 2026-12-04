"""Recover multi-row dark captions outside conventional manga balloons."""
import cv2
import numpy as np

from .color_text import color_seed, vertical_color_regions, combine_color_regions
from .text_evidence import aligned_glyphs
from .caption_rows import extend_rows


def varied_glyphs(binary, minimum=3):
    count, labels, stats, _ = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8), 8)
    shapes = set()
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if h < 5 or w < 2 or area < 6:
            continue
        glyph = (labels[y:y+h, x:x+w] == index).astype(np.uint8)
        shapes.add(cv2.resize(glyph, (20, 20), interpolation=cv2.INTER_NEAREST).tobytes())
    return len(shapes) >= minimum


def detect_dark_text(rgb, light=False):
    if light:
        rgb = 255-rgb
    seed = color_seed(rgb, [20, 20, 20])
    vertical = vertical_color_regions(rgb, (seed > 0).astype(np.uint8), minimum=4, white_ring=.65)
    for region in vertical:
        region['detection_source'] = 'light_text' if light else 'dark_text'
        region['ink_mode'] = 'light_on_dark' if light else 'dark_on_light'
        if light:
            region['text_color_hint'] = (255-np.array(region['text_color_hint'])).tolist()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    uniform = max(np.mean(gray >= 240), np.mean(gray <= 15)) >= .9
    glyphs = np.zeros_like(seed)
    heights = []
    limit = min(120, max(32, round(min(seed.shape)*.18)))
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if not (3 <= h <= limit and 2 <= w <= limit and area >= 3 and .04 <= area/(w*h) <= .9):
            continue
        x1, y1, x2, y2 = max(0, x-2), max(0, y-2), min(seed.shape[1], x+w+2), min(seed.shape[0], y+h+2)
        component = (labels[y1:y2, x1:x2] == index).astype(np.uint8)
        ring = (cv2.dilate(component, np.ones((5, 5), np.uint8)) > 0) & (component == 0)
        interior_gray = gray[y1:y2, x1:x2][component > 0]
        baseline = float(np.median(interior_gray))
        if not np.any(ring) or np.mean(gray[y1:y2, x1:x2][ring].astype(float)-baseline >= 12) < .4:
            continue
        glyphs[y1:y2, x1:x2][component > 0] = 255
        heights.append(h)
    if len(heights) < 8:
        return vertical
    size = float(np.percentile(heights, 90))
    joined = cv2.dilate(glyphs, np.ones((3, max(5, round(size*1.5))), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    rows = []
    for index in range(1, count):
        x, y, w, h, _ = map(int, stats[index])
        if h < size*.5 or h > size*2.2 or w < h*3:
            continue
        yy, xx = np.nonzero((labels[y:y+h, x:x+w] == index) & (glyphs[y:y+h, x:x+w] > 0))
        if not len(xx):
            continue
        left, top, right, bottom = x+int(xx.min()), y+int(yy.min()), x+int(xx.max())+1, y+int(yy.max())+1
        patch = seed[top:bottom, left:right]
        if not .025 <= np.mean(patch > 0) <= .55 or not aligned_glyphs(patch, minimum=5):
            continue
        rows.append([left, top, right, bottom])
    continuation = color_seed(rgb, [20, 20, 20], soft=True)
    background = cv2.GaussianBlur(rgb.astype(np.float32), (31, 31), 0)
    ratios = rgb.astype(np.float32)/np.maximum(background, 1)
    continuation[np.max(ratios, axis=2)-np.min(ratios, axis=2) > .1] = 0
    support = continuation.copy()
    values = gray[glyphs > 0]
    if len(values):
        support[gray > min(245, np.percentile(values, 85)+15)] = 0
    rows = extend_rows(continuation, rows, support, minimum_anchors=2)
    # Group by both horizontal position and line spacing, so a page's left and
    # right paragraphs do not become one giant bounding box.
    groups = []
    for row in sorted(rows, key=lambda box: (box[1], box[0])):
        for group in groups:
            previous = group[-1]
            thickness = max(row[3]-row[1], previous[3]-previous[1])
            overlap = min(row[2], previous[2])-max(row[0], previous[0])
            ratio = (row[3]-row[1])/max(1, previous[3]-previous[1])
            consistent = .3 <= ratio <= 3 if thickness < 12 else .6 <= ratio <= 1.7
            if consistent and 0 <= row[1]-previous[3] <= thickness*(3 if uniform else 1.8) and overlap >= min(row[2]-row[0], previous[2]-previous[0])*.6:
                group.append(row)
                break
        else:
            groups.append([row])
    result = []
    for group in groups:
        if len(group) < 2 and not (uniform and group[0][2]-group[0][0] >= gray.shape[1]*.65 and aligned_glyphs(seed[group[0][1]:group[0][3], group[0][0]:group[0][2]], minimum=8)):
            continue
        x, y = min(a[0] for a in group), min(a[1] for a in group)
        r, b = max(a[2] for a in group), max(a[3] for a in group)
        # Dark contrast rings around white glyphs are background, not a second
        # dark paragraph. The inverted/light path handles these glyphs instead.
        if np.mean(gray[y:b, x:r] < 96) > .6:
            continue
        if not varied_glyphs(seed[y:b, x:r]):
            continue
        group = [row for row in group if np.count_nonzero(continuation[row[1]:row[3], row[0]:row[2]]) >= 6]
        if not group:
            continue
        x, y = min(row[0] for row in group), min(row[1] for row in group)
        r, b = max(row[2] for row in group), max(row[3] for row in group)
        x1, y1, x2, y2 = max(0, x-8), max(0, y-8), min(rgb.shape[1], r+8), min(rgb.shape[0], b+8)
        result.append({'bbox': [x1, y1, x2, y2], 'bubble': np.full((y2-y1, x2-x1), 255, np.uint8),
                       'text_bbox': [x, y, r, b], 'text_direction': 'horizontal', 'confidence': 0.,
                       'refined': False, 'detection_source': 'light_text' if light else 'dark_text', 'ink_mode': 'light_on_dark' if light else 'dark_on_light',
                       'text_color_hint': [235, 235, 235] if light else [20, 20, 20], 'color_text_lines': group})
    # Horizontal baselines through a vertical paragraph are not new dialogue.
    return combine_color_regions(vertical, result, 255-rgb if light else rgb, vertical_coverage=.5)
