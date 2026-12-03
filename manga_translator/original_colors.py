"""Estimate source glyph colors without copying source glyph shapes."""
import cv2
import numpy as np
from .geometry import safe_mask, text_color

DIRECTIONS = {'right': (1, 0), 'down_right': (1, 1), 'down': (0, 1),
              'down_left': (-1, 1), 'left': (-1, 0), 'up_left': (-1, -1),
              'up': (0, -1), 'up_right': (1, -1)}


def source_colors(rgb, bubble, ink, polarity='auto'):
    safe = safe_mask(bubble) > 0
    background_pixels = rgb[safe & (ink == 0)]
    background = np.median(background_pixels, axis=0) if len(background_pixels) >= 10 else np.median(rgb[safe], axis=0) if np.any(safe) else np.array([255]*3)
    delta = np.linalg.norm(rgb.astype(np.float32)-background, axis=2)
    selected = safe & (ink > 0) & (delta > 55)
    chroma = rgb.max(axis=2).astype(float)-rgb.min(axis=2)
    colored = selected & (chroma > 35)
    # Prefer colored fills to their black/white outline when enough color exists.
    if np.count_nonzero(colored) >= max(18, np.count_nonzero(selected)*.12):
        selected = colored
    else:
        values = delta[selected]
        if len(values):
            selected &= delta >= np.percentile(values, 45)
    ys, xs = np.nonzero(selected)
    fallback = np.array(text_color(rgb, bubble, ink, polarity), dtype=np.float32)
    if len(xs) < 18:
        return {'mode': 'solid', 'color': fallback, 'summary': '표본 부족 · 원본 단색 유지'}
    stride = max(1, len(xs)//6000)
    xs, ys = xs[::stride], ys[::stride]
    colors = rgb[ys, xs].astype(np.float32)
    # Antialiasing creates dozens of neutral edge shades around a single ink.
    # A dominant black/white core is not a spatial multi-colour text palette.
    neutral = np.max(colors, axis=1)-np.min(colors, axis=1) <= 12
    endpoint = 0 if float(np.mean(background)) >= 128 else 255
    cores = neutral & (np.max(np.abs(colors-endpoint), axis=1) <= 16)
    if np.mean(neutral) >= .95 and np.mean(cores) >= .55:
        return {'mode': 'solid', 'color': np.median(colors[cores], axis=0), 'summary': '원본 단색 추정'}
    x = (xs-xs.min())/max(1, int(xs.max()-xs.min()))
    y = (ys-ys.min())/max(1, int(ys.max()-ys.min()))
    median = np.median(colors, axis=0)
    variation = float(np.mean((colors-median)**2))
    if variation < 100:
        return {'mode': 'solid', 'color': median, 'summary': '원본 단색 추정'}
    design = np.column_stack((np.ones(len(x)), x, y))
    coefficients, _, rank, _ = np.linalg.lstsq(design, colors, rcond=None)
    predicted = design @ coefficients
    error = float(np.mean((predicted-colors)**2))
    if rank == 3 and error < variation*.38:
        _, _, vt = np.linalg.svd(coefficients[1:], full_matrices=False)
        channel = vt[0]
        vector = coefficients[1:] @ channel
        if vector[np.argmax(np.abs(vector))] < 0:
            vector = -vector
        direction = max(DIRECTIONS, key=lambda key: np.dot(vector, np.array(DIRECTIONS[key])/np.linalg.norm(DIRECTIONS[key])))
        return {'mode': 'gradient', 'coefficients': coefficients, 'summary': '원본 그라디언트 추정', 'direction': direction}
    # Discrete/multiple colors: form a low resolution spatial palette, filling
    # empty cells by the nearest sampled cell. No source lettering is copied.
    grid = np.zeros((8, 8, 3), np.float32)
    valid = np.zeros((8, 8), bool)
    gx, gy = np.minimum(7, (x*8).astype(int)), np.minimum(7, (y*8).astype(int))
    for row in range(8):
        for col in range(8):
            members = colors[(gx == col) & (gy == row)]
            if len(members):
                grid[row, col] = np.median(members, axis=0)
                valid[row, col] = True
    points = np.argwhere(valid)
    for row, col in np.argwhere(~valid):
        nearest = points[np.argmin(np.sum((points-[row, col])**2, axis=1))]
        grid[row, col] = grid[tuple(nearest)]
    return {'mode': 'multicolor', 'grid': grid, 'summary': '원본 여러 색 위치별 추정'}


def apply_source_colors(rgba, style):
    ys, xs = np.nonzero(rgba[:, :, 3])
    if not len(xs):
        return rgba
    width, height = int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)
    x, y = (xs-xs.min())/max(1, width-1), (ys-ys.min())/max(1, height-1)
    if style['mode'] == 'gradient':
        colors = np.column_stack((np.ones(len(xs)), x, y)) @ style['coefficients']
    elif style['mode'] == 'multicolor':
        field = cv2.resize(style['grid'], (width, height), interpolation=cv2.INTER_LINEAR)
        colors = field[ys-ys.min(), xs-xs.min()]
    else:
        colors = style['color']
    rgba[ys, xs, :3] = np.clip(np.round(colors), 0, 255).astype(np.uint8)
    return rgba
