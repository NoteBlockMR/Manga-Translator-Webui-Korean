import re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fonts import resolve_font
from .geometry import safe_mask, dark_background, text_color
from .original_colors import source_colors, apply_source_colors
from . import inpainting


def largest_rectangle(mask):
    """Largest axis-aligned rectangle entirely inside an arbitrary pixel mask."""
    heights = np.zeros(mask.shape[1], dtype=np.int32)
    best_area, best = 0, None
    for y, row in enumerate(mask > 0):
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x in range(len(heights) + 1):
            h = int(heights[x]) if x < len(heights) else 0
            start = x
            while stack and stack[-1][1] > h:
                left, height = stack.pop()
                if (x - left) * height > best_area:
                    best_area = (x - left) * height
                    best = left, y - height + 1, x, y + 1
                start = left
            if not stack or stack[-1][1] < h:
                stack.append((start, h))
    return best


def wrap_text(text, font, width):
    lines = []
    for paragraph in text.split('\n'):
        line = ''
        for word in re.findall(r'\S+', paragraph):
            candidate = (line + ' ' + word).strip()
            if font.getlength(candidate) <= width:
                line = candidate
                continue
            if line:
                lines.append(line)
                line = ''
            # Split only words that cannot fit on a line by themselves.
            for char in word:
                if line and font.getlength(line + char) > width:
                    lines.append(line)
                    line = ''
                line += char
        lines.append(line.rstrip())
    return lines


def center_text_layer(layer, safe):
    """Center visible glyph bounds in the main balloon body, avoiding its tail."""
    bounds = layer.getbbox()
    if bounds is None:
        return layer
    x, y, r, b = bounds
    width, height = r-x, b-y
    binary = (safe > 0).astype(np.uint8)
    if width > binary.shape[1] or height > binary.shape[0]:
        return layer
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    core = (distance >= distance.max()*.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, 8)
    if count <= 1:
        return layer
    main = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    yy, xx = np.nonzero(labels == main)
    cx, cy = float(np.median(xx)), float(np.median(yy))
    integral = cv2.integral(binary)
    sums = integral[height:, width:]-integral[:-height, width:]-integral[height:, :-width]+integral[:-height, :-width]
    ys, xs = np.nonzero(sums == width*height)
    if not len(xs):
        return layer
    costs = (xs+(width-1)/2-cx)**2+(ys+(height-1)/2-cy)**2
    index = int(np.argmin(costs))
    centered = Image.new('RGBA', layer.size)
    centered.paste(layer.crop(bounds), (int(xs[index]), int(ys[index])))
    return centered


def vertical_lines(text, rows):
    """Balance column lengths while preserving every syllable and its order."""
    lines = []
    for paragraph in text.split('\n'):
        chars = paragraph.replace(' ', '\u3000')
        if not chars:
            lines.append('')
            continue
        count = (len(chars)+rows-1)//rows
        size, extra = divmod(len(chars), count)
        start = 0
        for column in range(count):
            end = start+size+(column < extra)
            lines.append(chars[start:end])
            start = end
    return lines


def apply_text_fill(rgba, mode, start, end, direction):
    """Color only glyph pixels, with interpolation across the full text block."""
    if mode == 'auto':
        return rgba
    if mode not in ('solid', 'gradient'):
        raise ValueError('알 수 없는 글자 색상 모드입니다.')
    def color(value):
        if not re.fullmatch(r'#[0-9a-fA-F]{6}', value):
            raise ValueError('글자 색상은 #RRGGBB 형식이어야 합니다.')
        return np.array([int(value[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32)
    first, last = color(start), color(end)
    ys, xs = np.nonzero(rgba[:, :, 3])
    if not len(xs):
        return rgba
    x = (xs-xs.min()) / max(1, int(xs.max()-xs.min()))
    y = (ys-ys.min()) / max(1, int(ys.max()-ys.min()))
    ramps = {'down': y, 'up': 1-y, 'right': x, 'left': 1-x,
             'down_right': (x+y)/2, 'up_left': 1-(x+y)/2,
             'down_left': (1-x+y)/2, 'up_right': (x+1-y)/2}
    if direction not in ramps:
        raise ValueError('알 수 없는 그라디언트 방향입니다.')
    ramp = ramps[direction] if mode == 'gradient' else np.zeros_like(x)
    rgba[ys, xs, :3] = np.round(first[None, :]*(1-ramp[:, None]) + last[None, :]*ramp[:, None]).astype(np.uint8)
    return rgba


def background_color(rgb, safe, erase):
    """Estimate the dominant RGB background away from the selected glyphs."""
    excluded = cv2.dilate(erase, np.ones((7, 7), np.uint8)) > 0
    samples = rgb[(safe > 0) & ~excluded]
    includes_ink = False
    if len(samples) < 20:
        samples = rgb[(safe > 0) & (erase == 0)]
    if len(samples) < 20:
        samples = rgb[safe > 0]
        includes_ink = True
    if not len(samples):
        return None, False
    samples = samples[::max(1, len(samples)//12000)]
    bins = samples.astype(np.int32)//16
    keys = bins[:, 0]*256 + bins[:, 1]*16 + bins[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    dominant = samples[keys == values[np.argmax(counts)]]
    color = np.median(dominant, axis=0)
    distance = np.max(np.abs(samples.astype(float)-color), axis=1)
    flat = float(np.mean(distance <= 18)) >= (.75 if includes_ink else .95)
    return np.round(color).astype(np.uint8), flat


def erase_region(rgb, bubble, ink, margin, method, progress, cancel_token, polarity='auto'):
    safe = safe_mask(bubble, margin)
    erase = ((ink > 0) & (safe > 0)).astype(np.uint8)*255
    if cancel_token:
        cancel_token.check()
    if not np.any(erase):
        return rgb.copy(), '지울 글자 마스크가 비어 있습니다.'
    if method == 'lama':
        return inpainting.fill(rgb, erase, progress, cancel_token)
    warning = ''
    if method in ('auto', 'background'):
        color, flat = background_color(rgb, safe, erase)
        if color is None:
            return rgb.copy(), '배경색 표본을 찾지 못했습니다. 영역과 마스크를 확인하세요.'
        if flat or method == 'background':
            output = rgb.copy()
            output[erase > 0] = color
            return output, '' if flat else '단색 배경색으로 지웠습니다. 무늬가 있는 곳은 AI 채우기를 사용하세요.'
        warning = '무늬·그라디언트 배경은 AI 채우기를 사용하면 더 자연스럽게 지울 수 있습니다.'
    elif method != 'telea':
        raise ValueError('지원하지 않는 글자 지우기 방식입니다.')
    inverted = dark_background(rgb, bubble, polarity)
    working = 255-rgb if inverted else rgb
    cleaned = cv2.inpaint(working, erase, 3, cv2.INPAINT_TELEA)
    if inverted:
        cleaned = 255-cleaned
    cleaned[erase == 0] = rgb[erase == 0]
    return cleaned, warning


def compose_region(rgb, bubble, ink, text, margin=3, max_font=42, font_id='',
                   text_fill='auto', color_start='#ff4d8d', color_end='#7856ff', gradient_direction='down',
                   writing_mode='auto', reference_rgb=None, inpaint_method='auto', erase_only=False,
                   fill_progress=lambda message: None, cancel_token=None, polarity='auto', text_direction=''):
    """Erase only selected ink, then place complete text inside a safe rectangle."""
    safe = safe_mask(bubble, margin)
    if writing_mode == 'auto':
        if text_direction in ('vertical','horizontal'):
            writing_mode=text_direction
        else:
            ys,xs=np.nonzero(ink)
            writing_mode='vertical' if len(xs) and np.ptp(ys)+1>(np.ptp(xs)+1)*1.4 else 'horizontal'
    if erase_only:
        return erase_region(rgb, bubble, ink, margin, inpaint_method, fill_progress, cancel_token, polarity)
    rect = largest_rectangle(safe)
    if not rect or not text.strip():
        return rgb.copy(), '배치할 번역문이나 충분한 내부 공간이 없습니다.'
    x1, y1, x2, y2 = rect
    padding = max(2, round(min(x2-x1, y2-y1) * .04))
    width, height = x2-x1-2*padding, y2-y1-2*padding
    selected = None
    path = resolve_font(font_id)
    for size in range(int(max_font), 5, -1):
        font = ImageFont.truetype(path, size)
        ascent, descent = font.getmetrics()
        line_height = ascent + descent + max(1, int(size * .12))
        if writing_mode in ('vertical', 'vertical_rl'):
            rows = int(height // line_height)
            if rows < 1:
                continue
            lines = vertical_lines(text, rows)
            fits = len(lines)*line_height <= width and all(font.getlength(char) <= line_height for char in text)
        else:
            lines = wrap_text(text, font, width)
            fits = len(lines)*line_height <= height and all(font.getlength(line) <= width for line in lines)
        if fits:
            selected = font, lines, line_height, size
            break
    if selected is None:
        return rgb.copy(), '번역문이 너무 길어 배치하지 못했습니다. 문장을 줄이거나 영역을 조정하세요.'
    font, lines, line_height, size = selected
    cleaned, fill_warning = erase_region(rgb, bubble, ink, margin, inpaint_method, fill_progress, cancel_token, polarity)
    layer = Image.new('RGBA', (rgb.shape[1], rgb.shape[0]))
    draw = ImageDraw.Draw(layer)
    top = y1 + (y2-y1-len(lines)*line_height) / 2
    reference = rgb if reference_rgb is None else reference_rgb
    foreground = (*text_color(reference, bubble, ink, polarity), 255)
    if writing_mode in ('vertical', 'vertical_rl'):
        block_left=x1+(x2-x1-len(lines)*line_height)/2
        for column, line in enumerate(lines):
            top = y1 + (y2-y1-max(map(len, lines))*line_height)/2
            for row, char in enumerate(line):
                index=column if writing_mode=='vertical' else len(lines)-1-column
                left=block_left+(index+.5)*line_height-font.getlength(char)/2
                draw.text((left, top+row*line_height), char, font=font, fill=foreground)
    else:
        for index, line in enumerate(lines):
            left = x1 + (x2-x1-font.getlength(line)) / 2
            draw.text((left, top + index*line_height), line, font=font, fill=foreground)
    layer = center_text_layer(layer, safe)
    style = source_colors(reference, bubble, ink, polarity) if text_fill == 'auto' else None
    rgba = apply_source_colors(np.array(layer), style) if style else apply_text_fill(np.array(layer), text_fill, color_start, color_end, gradient_direction)
    alpha = rgba[:, :, 3].astype(np.float32) / 255
    alpha[safe == 0] = 0
    output = np.round(cleaned * (1-alpha[:, :, None]) + rgba[:, :, :3] * alpha[:, :, None]).astype(np.uint8)
    output[safe == 0] = rgb[safe == 0]
    notes = ['글자가 작습니다. 번역문을 짧게 다듬으면 읽기 좋습니다.'] if size < 11 else []
    if fill_warning:
        notes.append(fill_warning)
    if style:
        notes.append(style['summary'])
    return output, ' · '.join(notes)
