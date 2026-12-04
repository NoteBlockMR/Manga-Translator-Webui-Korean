"""Geometric text evidence to reject texture fragments, not an OCR model."""
import cv2
import numpy as np
from .geometry import normalized_gray, safe_mask


def repeated_outline_boxes(binary):
    """Reject repeated geometric window outlines, not merely repeated glyphs."""
    pixels = (binary > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pixels, 8)
    boxes, boxed_ink = 0, 0
    total = int(np.count_nonzero(pixels))
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if min(w, h) < 6 or area/(w*h) >= .7:
            continue
        component = labels[y:y+h, x:x+w] == index
        for thickness in range(1, min(6, min(w, h)//3)+1):
            outline = np.ones((h, w), bool)
            outline[thickness:-thickness, thickness:-thickness] = False
            union = np.count_nonzero(component | outline)
            if union and np.count_nonzero(component & outline)/union >= .985:
                boxes += 1
                boxed_ink += area
                break
    return boxes >= 3 and boxed_ink >= total*.9


def aligned_glyphs(binary, minimum=3):
    count, _, stats, centers = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8), 8)
    pieces = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if h < 3 or w < 1 or area < 3 or not .08 <= w/h <= 5:
            continue
        if area/(w*h) > .9 or max(w, h) > min(180, max(binary.shape)*.7):
            continue
        pieces.append((centers[index], max(w, h)))
    if len(pieces) > 512:
        return False
    for axis in (0, 1):
        for center, size in pieces:
            peers = [(point, side) for point, side in pieces if .45*size <= side <= 2.2*size and abs(point[1-axis]-center[1-axis]) <= max(3, size*.65)]
            positions = sorted(point[axis] for point, _ in peers)
            if len(positions) < minimum:
                continue
            distinct = [positions[0]]
            for position in positions[1:]:
                if position-distinct[-1] >= max(3, size*.6):
                    distinct.append(position)
            required_span = max(8 if minimum == 2 else 14, size*(.9 if minimum == 2 else 1.8))
            if len(distinct) >= minimum and distinct[-1]-distinct[0] >= required_span:
                return True
    return False


def has_text_layout(rgb, bubble, confidence=0.):
    ys, xs = np.nonzero(bubble)
    if not len(xs) or min(np.ptp(xs)+1, np.ptp(ys)+1) < 14:
        return False
    safe = safe_mask(bubble, 2) > 0
    if np.count_nonzero(safe) < 100:
        return False
    gray = normalized_gray(rgb, bubble)
    background = float(np.percentile(gray[safe], 75))
    binary = (gray < min(180, background-35)) & safe
    if repeated_outline_boxes(binary):
        return False
    if not .005 <= np.count_nonzero(binary)/np.count_nonzero(safe) <= .5:
        return False
    if aligned_glyphs(binary, minimum=2):
        return True
    if confidence >= .8:
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), 8)
        return any(5 <= stats[i, cv2.CC_STAT_WIDTH] <= stats[i, cv2.CC_STAT_HEIGHT]*2 and
                   stats[i, cv2.CC_STAT_HEIGHT] >= 8 and stats[i, cv2.CC_STAT_AREA] >= 15
                   for i in range(1, count))
    return False
