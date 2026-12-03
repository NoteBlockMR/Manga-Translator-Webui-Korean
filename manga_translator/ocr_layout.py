"""Read shaped paragraphs as ordered lines before the OCR square resize."""
import numpy as np
import cv2
from PIL import Image

from .text_regions import split_vertical_boxes
from .geometry import reading_order


def blank_boundary(counts, lower, target, end):
    # A one-pixel gap inside a kanji is not a safe character boundary.
    blank = counts == 0
    runs, start = [], None
    for index, value in enumerate(np.r_[blank, False]):
        if value and start is None:
            start = index
        if not value and start is not None:
            if index-start >= 3:
                runs.append((start, index))
            start = None
    before = [b for a, b in runs if lower <= a and b <= target]
    if before:
        return before[-1]
    following = [b for a, b in runs if a >= target]
    return following[0] if following else end


def split_line(crop, vertical=False, max_aspect=7):
    pixels = np.array(crop.convert('RGB'))
    gray = np.array(crop.convert('L'))
    length, thickness = (crop.height, crop.width) if vertical else (crop.width, crop.height)
    if length <= thickness*max_aspect:
        return [crop]
    counts = np.sum(gray < 180, axis=1 if vertical else 0)
    step, start, pieces = max(32, int(thickness*(max_aspect-1))), 0, []
    while start < length:
        end = min(length, start+step)
        if end < length:
            end = blank_boundary(counts, start+step//2, end, length)
        if np.any(counts[start:end]):
            pieces.append(Image.fromarray(pixels[start:end] if vertical else pixels[:, start:end]))
        start = end
    return pieces


def vertical_paragraph(crop):
    rgb = np.array(crop.convert('RGB'))
    # OCR crops already contain isolated glyphs. Keep even a one-pixel gutter;
    # the detector's wider grouping gap can fuse tightly typeset columns.
    columns = split_vertical_boxes([{'bbox': [0, 0, crop.width, crop.height], 'confidence': 0.}], rgb, True, column_gap=1)
    if len(columns) < 2:
        return split_line(crop, True, 12)
    pieces = []
    for column in reading_order(columns):
        x, y, r, b = column['bbox']
        line = Image.new('RGB', (r-x+6, b-y+6), 'white')
        line.paste(crop.crop((x, y, r, b)), (3, 3))
        pieces.extend(split_line(line, True, 12))
    return pieces


def horizontal_paragraph(crop, max_aspect=7):
    gray = np.array(crop.convert('L'))
    active = np.sum(gray < 180, axis=1) > 0
    spans, start = [], None
    for row, value in enumerate(np.r_[active, False]):
        if value and start is None:
            start = row
        if not value and start is not None:
            spans.append([start, row])
            start = None
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray < 180).astype(np.uint8), 8)
    sizes = [int(h) for _, _, _, h, area in stats[1:] if h >= 2 and area >= 2]
    size = float(np.percentile(sizes, 80)) if sizes else 8.
    merged = []
    for top, bottom in spans:
        previous = merged[-1] if merged else None
        if previous and (previous[1]-previous[0] < size*.45 or bottom-top < size*.45) and top-previous[1] <= max(2, size*.25) and bottom-previous[0] <= size*1.4:
            previous[1] = bottom
        else:
            merged.append([top, bottom])
    spans = merged
    if len(spans) < 2:
        return split_line(crop, False, max_aspect)
    pieces = []
    for top, bottom in spans:
        yy, xx = np.nonzero(gray[top:bottom] < 180)
        if not len(xx):
            continue
        left, right = int(xx.min()), int(xx.max())+1
        line = Image.new('RGB', (right-left+6, bottom-top+6), 'white')
        line.paste(crop.crop((left, top, right, bottom)), (3, 3))
        pieces.extend(split_line(line, False, max_aspect))
    return pieces
