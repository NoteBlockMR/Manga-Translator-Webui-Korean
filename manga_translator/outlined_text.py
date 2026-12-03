"""Recover bright outlined vertical captions anchored by learned text boxes."""
import cv2
import numpy as np

from .text_evidence import aligned_glyphs


def bright_seed(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    seed = ((hsv[:, :, 1] < 65) & (hsv[:, :, 2] >= 185)).astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
    result = np.zeros_like(seed)
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if area < 2:
            continue
        x1, y1, x2, y2 = max(0, x-2), max(0, y-2), min(seed.shape[1], x+w+2), min(seed.shape[0], y+h+2)
        component = (labels[y1:y2, x1:x2] == index).astype(np.uint8)
        ring = (cv2.dilate(component, np.ones((5, 5), np.uint8)) > 0) & (component == 0)
        if np.any(ring) and np.mean(gray[y1:y2, x1:x2][ring] < 70) >= .55:
            result[y1:y2, x1:x2][component > 0] = 255
    return result


def detect_outlined_vertical(rgb, lines):
    height, width = rgb.shape[:2]
    candidates = [dict(line) for line in lines
                  if line['confidence'] >= .3 and
                  line['bbox'][3]-line['bbox'][1] > (line['bbox'][2]-line['bbox'][0])*3]
    # Only overlapping fragments of the same column may be reunited. Distant
    # parallel columns and vertically separated balloons stay independent.
    groups = []
    for line in sorted(candidates, key=lambda item: item['bbox'][1]):
        x, y, r, b = line['bbox']
        for group in groups:
            ax, ay, ar, ab = group['bbox']
            overlap = min(r, ar)-max(x, ax)
            if overlap >= min(r-x, ar-ax)*.75 and min(b, ab) > max(y, ay):
                group['bbox'] = [min(x, ax), min(y, ay), max(r, ar), max(b, ab)]
                group['confidence'] = max(group['confidence'], line['confidence'])
                break
        else:
            groups.append(line)
    result = []
    for group in groups:
        if group['confidence'] < .45:
            continue
        x, y, r, b = group['bbox']
        patch = rgb[y:b, x:r]
        seed = bright_seed(patch)
        if not .025 <= np.mean(seed > 0) <= .5 or not aligned_glyphs(seed, minimum=6):
            continue
        ring = (cv2.dilate(seed, np.ones((7, 7), np.uint8)) > 0) & (seed == 0)
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        if not np.any(ring) or np.mean(gray[ring] < 70) < .7:
            continue
        yy, xx = np.nonzero(seed)
        tx, ty, tr, tb = x+int(xx.min()), y+int(yy.min()), x+int(xx.max())+1, y+int(yy.max())+1
        x1, y1, x2, y2 = max(0, tx-8), max(0, ty-8), min(width, tr+8), min(height, tb+8)
        result.append({'bbox': [x1, y1, x2, y2], 'bubble': np.full((y2-y1, x2-x1), 255, np.uint8),
                       'text_bbox': [tx, ty, tr, tb], 'text_direction': 'vertical',
                       'confidence': group['confidence'], 'refined': False,
                       'detection_source': 'outlined_text', 'ink_mode': 'light_on_dark'})
    return result
