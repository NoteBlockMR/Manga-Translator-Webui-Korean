"""Recover multi-row dark captions outside conventional manga balloons."""
import cv2
import numpy as np

from .color_text import color_seed
from .text_evidence import aligned_glyphs


def detect_dark_text(rgb):
    seed = color_seed(rgb, [20, 20, 20])
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    glyphs = np.zeros_like(seed)
    heights = []
    limit = min(90, max(24, round(min(seed.shape)*.06)))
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
        return []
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
    # Group by both horizontal position and line spacing, so a page's left and
    # right paragraphs do not become one giant bounding box.
    groups = []
    for row in sorted(rows, key=lambda box: (box[1], box[0])):
        for group in groups:
            previous = group[-1]
            thickness = max(row[3]-row[1], previous[3]-previous[1])
            overlap = min(row[2], previous[2])-max(row[0], previous[0])
            if 0 <= row[1]-previous[3] <= thickness*1.8 and overlap >= min(row[2]-row[0], previous[2]-previous[0])*.6:
                group.append(row)
                break
        else:
            groups.append([row])
    result = []
    for group in groups:
        if len(group) < 2:
            continue
        x, y = min(a[0] for a in group), min(a[1] for a in group)
        r, b = max(a[2] for a in group), max(a[3] for a in group)
        padding = max(3, round(np.median([row[3]-row[1] for row in group])))
        left, right = max(0, x-padding), min(rgb.shape[1], r+padding)
        complete = []
        for index, (_, top, _, bottom) in enumerate(group):
            top = max(0, top-2, (group[index-1][3]+top)//2 if index else 0)
            bottom = min(rgb.shape[0], bottom+2, (bottom+group[index+1][1])//2 if index+1 < len(group) else rgb.shape[0])
            yy, xx = np.nonzero(seed[top:bottom, left:right])
            if len(xx):
                complete.append([left+int(xx.min()), top+int(yy.min()), left+int(xx.max())+1, top+int(yy.max())+1])
        group = complete
        if not group:
            continue
        x, r = min(row[0] for row in group), max(row[2] for row in group)
        x1, y1, x2, y2 = max(0, x-8), max(0, y-8), min(rgb.shape[1], r+8), min(rgb.shape[0], b+8)
        result.append({'bbox': [x1, y1, x2, y2], 'bubble': np.full((y2-y1, x2-x1), 255, np.uint8),
                       'text_bbox': [x, y, r, b], 'text_direction': 'horizontal', 'confidence': 0.,
                       'refined': False, 'detection_source': 'dark_text', 'ink_mode': 'dark_on_light',
                       'text_color_hint': [20, 20, 20], 'color_text_lines': group})
    return result
