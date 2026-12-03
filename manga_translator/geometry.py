"""Pixel masks, conservative ink extraction, and page reading order."""
import cv2
import numpy as np


def fill_holes(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(result, contours, -1, 255, cv2.FILLED)
    return result


def dark_background(rgb, mask, polarity='auto'):
    """Infer polarity from the dominant protected interior, not its outline."""
    if polarity in ('light_on_dark', 'dark_on_light'):
        return polarity == 'light_on_dark'
    interior = cv2.erode((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if np.count_nonzero(interior) < 20:
        interior = mask > 0
    if not np.any(interior):
        return False
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.nonzero(interior)
    x1, x2, y1, y2 = int(xs.min()), int(xs.max())+1, int(ys.min()), int(ys.max())+1
    center = np.zeros_like(interior)
    dx, dy = (x2-x1)//5, (y2-y1)//5
    center[y1+dy:y2-dy, x1+dx:x2-dx] = True
    core = center & interior
    # Rays and artwork around a narration block must not dominate its polarity.
    samples = core if np.count_nonzero(core) >= 20 else interior
    return bool(np.median(gray[samples]) < 128)


def normalized_gray(rgb, mask, polarity='auto'):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return 255-gray if dark_background(rgb, mask, polarity) else gray


def text_color(rgb, bubble, ink, polarity='auto'):
    """Sample the original high-contrast glyph cores, excluding expanded ink."""
    inverted = dark_background(rgb, bubble, polarity)
    gray = normalized_gray(rgb, bubble, polarity)
    interior = safe_mask(bubble) > 0
    fallback = (245, 245, 245) if inverted else (20, 22, 28)
    if not np.any(interior):
        return fallback
    background = float(np.percentile(gray[interior], 70))
    candidates = (ink > 0) & interior & (gray < background-40)
    if np.count_nonzero(candidates) < 5:
        return fallback
    core = candidates & (gray <= np.percentile(gray[candidates], 40))
    color = np.median(rgb[core], axis=0)
    return tuple(int(channel) for channel in color)


def refine_bubble(rgb, initial):
    """Snap to a closed interior in either polarity; reject leaking backgrounds."""
    initial = (initial > 0).astype(np.uint8) * 255
    if not np.any(initial):
        return initial, False
    gray = normalized_gray(rgb, initial)
    bright = gray[initial > 0]
    cutoff = max(130, min(225, int(np.percentile(bright, 65)) - 25))
    white = (gray >= cutoff).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    best, score = None, 0.0
    initial_area = np.count_nonzero(initial)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < initial_area * .2 or area > initial_area * 1.8:
            continue
        if x == 0 or y == 0 or x + w >= white.shape[1] or y + h >= white.shape[0]:
            continue
        candidate = fill_holes((labels == i).astype(np.uint8) * 255)
        intersection = np.count_nonzero((candidate > 0) & (initial > 0))
        union = np.count_nonzero((candidate > 0) | (initial > 0))
        iou = intersection / max(union, 1)
        if iou > score:
            best, score = candidate, iou
    if best is not None and score >= .55:
        return best, True
    return initial, False


def safe_mask(mask, margin=3):
    return cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2))


def has_bubble_interior(rgb, mask):
    """Reject outlined lettering whose mask follows glyphs, not a balloon."""
    foreground = mask > 0
    area = np.count_nonzero(foreground)
    if area < 80:
        return False
    gray = normalized_gray(rgb, mask)
    cutoff = max(150, min(225, int(np.percentile(gray[foreground], 85)) - 20))
    light = ((gray >= cutoff) & foreground).astype(np.uint8)
    if np.count_nonzero(light) < area * .55:
        return False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(light, 8)
    if count <= 1:
        return False
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < area * .4:
        return False
    ys, xs = np.where(foreground)
    short_side = min(xs.max()-xs.min()+1, ys.max()-ys.min()+1)
    clearance = cv2.distanceTransform((labels == largest).astype(np.uint8), cv2.DIST_L2, 5)
    # Thin white outlines around dark glyphs lack this broad blank interior.
    required = max(1.5, short_side * .035)
    return bool(clearance.max() >= max(2.2, required) and np.count_nonzero(clearance >= required) >= area * .12)


def extract_ink(rgb, bubble, margin=3, expansion=1, polarity='auto'):
    """Select contrasting ink in either polarity, excluding attached outlines."""
    safe = safe_mask(bubble, margin)
    if np.count_nonzero(safe) < 20:
        return np.zeros_like(bubble)
    gray = normalized_gray(rgb, bubble, polarity)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 35, 12)
    # Adaptive thresholding leaves the solid centres of thick strokes unmasked.
    # On flat interiors, compare against the dominant background as well.
    samples = gray[safe > 0]
    level = int(np.argmax(np.bincount(samples, minlength=256)))
    flat = level >= 180 and np.mean(np.abs(samples.astype(float)-level) <= 12) >= .65
    if flat:
        ink[(gray < level-8) & (safe > 0)] = 255
    ink[safe == 0] = 0
    # Components touching the protected boundary often belong to the outline.
    edge = cv2.subtract(safe, cv2.erode(safe, np.ones((3, 3), np.uint8)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    result = np.zeros_like(ink)
    area = np.count_nonzero(safe)
    for i in range(1, count):
        pixels = labels == i
        if stats[i, cv2.CC_STAT_AREA] < 2 or stats[i, cv2.CC_STAT_AREA] > area * (.65 if flat else .18):
            continue
        if np.any(edge[pixels]):
            continue
        result[pixels] = 255
    if expansion:
        result = cv2.dilate(result, np.ones((2 * expansion + 1,) * 2, np.uint8))
    result[safe == 0] = 0
    return result


def polygons(mask, offset=(0, 0)):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(cv2.approxPolyDP(c, .6, True).reshape(-1, 2) + np.array(offset)).tolist()
            for c in contours if cv2.contourArea(c) >= 5]


def reading_order(regions):
    """Rows top to bottom, bubbles right to left within a row."""
    rows = []
    for region in sorted(regions, key=lambda r: r['bbox'][1]):
        x1, y1, x2, y2 = region['bbox']
        row = next((row for row in rows if min(row['bottom'], y2) - max(row['top'], y1)
                    > min(row['bottom'] - row['top'], y2 - y1) * .35), None)
        if row is None:
            rows.append({'top': y1, 'bottom': y2, 'items': [region]})
        else:
            row['items'].append(region)
            row['top'] = min(row['top'], y1)
            row['bottom'] = max(row['bottom'], y2)
    return [r for row in rows for r in sorted(row['items'], key=lambda r: -r['bbox'][0])]
