"""Local vision assistance for proposal verification and missed text recovery."""
import math
import re
import time
from typing import Literal

import cv2
import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .config import OLLAMA_URL
from .gpu_memory import MemoryTrace

DEFAULT_MODEL = 'PaddlePaddle/PaddleOCR-VL-1.8'


class Verdict(BaseModel):
    model_config = ConfigDict(extra='forbid')
    verdict: Literal['text', 'no_text', 'uncertain']
    text: str = Field(max_length=64)


class TextBox(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    bbox: list[int] = Field(min_length=4, max_length=4)
    text: str = Field(max_length=32)
    direction: Literal['horizontal', 'vertical']
    kind: Literal['dialogue', 'narration', 'effect', 'unknown']


class Discoveries(BaseModel):
    model_config = ConfigDict(extra='forbid')
    status: Literal['ok', 'uncertain', 'refused']
    regions: list[TextBox] = Field(max_length=32)


def normalized_box(box, window):
    if len(box) != 4 or any(isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1000 for value in box):
        raise ValueError('Invalid normalized text coordinates.')
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        raise ValueError('Empty text rectangle.')
    x, y, r, b = window
    return [x+round(left*(r-x)/1000), y+round(top*(b-y)/1000),
            x+round(right*(r-x)/1000), y+round(bottom*(b-y)/1000)]


def recovery_windows(width, height, edge=1024, overlap=128):
    def starts(length):
        return list(dict.fromkeys(min(value, max(0, length-edge))
                                 for value in range(0, max(1, length-edge+1), edge-overlap)))+[max(0, length-edge)]
    return list(dict.fromkeys((x, y, min(width, x+edge), min(height, y+edge))
                             for y in starts(height) for x in starts(width)))


def unload(model):
    try:
        with httpx.Client(timeout=10, trust_env=False) as client:
            response = client.post(f'{OLLAMA_URL}/api/generate', json={'model': model, 'keep_alive': 0})
            response.raise_for_status()
        return ''
    except Exception as exc:
        return str(exc)


def proposal_candidate(image, proposal, window, known_regions=()):
    """Use a loose semantic rectangle, then find ink in original-resolution pixels."""
    from .geometry import refine_bubble, dark_background
    from .color_text import color_seed
    from .storage import automatic_ink
    from .text_evidence import aligned_glyphs, repeated_outline_boxes
    box = normalized_box(proposal.bbox, window)
    x, y, r, b = box
    if r-x < 2 or b-y < 3 or not proposal.text.strip():
        return None
    padding = max(10, min(64, round(min(r-x, b-y)*.2)))
    bx, by, br, bb = max(0, x-padding), max(0, y-padding), min(image.width, r+padding), min(image.height, b+padding)
    rgb = np.array(image.crop((bx, by, br, bb)).convert('RGB'))
    bubble, refined = refine_bubble(rgb, np.full(rgb.shape[:2], 255, np.uint8))
    fx, fy, fr, fb = x-bx, y-by, r-bx, b-by
    focus = rgb[fy:fb, fx:fr]
    hint = [235, 235, 235] if dark_background(rgb, bubble) else [20, 20, 20]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    contrast = np.max(np.abs(rgb.astype(np.int16)-cv2.GaussianBlur(rgb, (31, 31), 0).astype(np.int16)), axis=2)
    vivid = (hsv[fy:fb, fx:fr, 1] >= 90) & (contrast[fy:fb, fx:fr] >= 12)
    owned_hint = None
    for known in known_regions:
        ax, ay, ar, ab = known.get('text_bbox') or known['bbox']
        overlap = max(0, min(r, ar)-max(x, ax))*max(0, min(b, ab)-max(y, ay))
        candidate_hint = known.get('text_color_hint')
        if candidate_hint and overlap >= (r-x)*(b-y)*.65:
            seed = color_seed(focus, candidate_hint, soft=True)
            if aligned_glyphs(seed, minimum=2):
                owned_hint = candidate_hint
                break
    if owned_hint is not None:
        hint = owned_hint
    else:
        # A large colored background must not outvote thin colored letters.
        # Examine every hue band and score glyph-sized components, not area.
        best_score = 0
        for peak in range(18):
            selected = vivid & (hsv[fy:fb, fx:fr, 0]//10 == peak)
            if np.count_nonzero(selected) < 16:
                continue
            candidate_hint = np.median(focus[selected], axis=0).astype(np.uint8).tolist()
            seed = color_seed(focus, candidate_hint, soft=True)
            if not .001 <= np.mean(seed > 0) <= .6 or not aligned_glyphs(seed, minimum=2):
                continue
            _, _, stats, _ = cv2.connectedComponentsWithStats((seed > 0).astype(np.uint8), 8)
            score = sum(int(area) for _, _, w, h, area in stats[1:]
                        if 3 <= h <= min(180, focus.shape[0]*.7) and 1 <= w <= min(180, focus.shape[1]*.7) and area >= 3)
            if score > best_score:
                hint, best_score = candidate_hint, score
    region = dict(bbox=[bx, by, br, bb], bubble=bubble, confidence=0., refined=refined,
                  text_direction=proposal.direction, detection_source='vision_assist',
                  ink_mode='auto', text_color_hint=hint)
    ink = automatic_ink(rgb, bubble, region)
    glyphs = color_seed(rgb, hint, soft=True)
    glyphs[bubble == 0] = 0
    if np.count_nonzero(ink) < 8 or repeated_outline_boxes(glyphs):
        return None
    if len(re.sub(r'\s', '', proposal.text)) >= 2 and not aligned_glyphs(glyphs, minimum=2):
        return None
    yy, xx = np.nonzero(ink)
    region['text_bbox'] = [bx+int(xx.min()), by+int(yy.min()), bx+int(xx.max())+1, by+int(yy.max())+1]
    region['ink_override'] = ink
    region['vision_evidence'] = dict(verdict='text', recovered=True, excerpt=proposal.text,
                                     kind=proposal.kind)
    return region


def ink_for(image, region):
    from .storage import automatic_ink, limit_text_ink
    if region.get('ink_override') is not None:
        return region['ink_override']
    return limit_text_ink(automatic_ink(np.array(image.crop(region['bbox']).convert('RGB')),
                                     region['bubble'], region), region)


def verification_crop(image, region):
    """Show only selected glyph cores; nearby writing cannot validate artwork."""
    from .color_text import color_seed
    from .geometry import dark_background
    rgb = np.array(image.crop(region['bbox']).convert('RGB'))
    selected = ink_for(image, region) > 0
    hint = region.get('text_color_hint')
    if hint is not None:
        selected &= color_seed(rgb, hint, soft=True) > 0
        pixels = np.full_like(rgb, 255)
        pixels[selected] = 0
    else:
        pixels = 255-rgb if dark_background(rgb, region['bubble'], region.get('ink_mode', 'auto')) else rgb.copy()
        pixels[~selected] = 255
    if not np.any(selected):
        return Image.new('RGB', (32, 32), 'white')
    yy, xx = np.nonzero(selected)
    bounds = (max(0, int(xx.min())-8), max(0, int(yy.min())-8),
              min(rgb.shape[1], int(xx.max())+9), min(rgb.shape[0], int(yy.max())+9))
    return Image.fromarray(pixels).crop(bounds)


def covered_ink(image, candidate, regions):
    ink = ink_for(image, candidate) > 0
    # Dilation around glyphs is erasure padding, not newly discovered writing.
    # Compare original glyph cores so a wider padding cannot create duplicates.
    if candidate.get('text_color_hint') is not None:
        from .color_text import color_seed
        ink &= color_seed(np.array(image.crop(candidate['bbox']).convert('RGB')),
                          candidate['text_color_hint'], soft=True) > 0
    covered = np.zeros(ink.shape, bool)
    x, y, r, b = candidate['bbox']
    for region in regions:
        ax, ay, ar, ab = region['bbox']
        ix, iy, ir, ib = max(x, ax), max(y, ay), min(r, ar), min(b, ab)
        if ir > ix and ib > iy:
            other = ink_for(image, region)
            covered[iy-y:ib-y, ix-x:ir-x] |= other[iy-ay:ib-ay, ix-ax:ir-ax] > 0
    return int(np.count_nonzero(ink & ~covered)) < 8


def assist(image, candidates, model=DEFAULT_MODEL, recover=True, context=4096,
           progress=lambda *args: None, cancel_token=None, separate_vertical_lines=False, backend=None):
    from PIL import ImageOps
    from .overlap import merge_detections
    if backend is None:
        from .paddle_vl import SpottingBackend
        backend = SpottingBackend()
    model = backend.model
    label = getattr(backend, 'display_name', 'PaddleOCR-VL')
    report = dict(model=model, model_name=label, context=None, status='complete', verified=0, rejected=0,
                  uncertain=0, recovered=0, scanned_windows=0, errors=[], started_at=time.time())
    kept = []
    windows = recovery_windows(image.width, image.height, edge=getattr(backend, 'tile_size', 1024)) if recover else []
    total = max(1, len(candidates)+len(windows))
    memory = MemoryTrace(model, track_ollama=False)
    inspect_text = backend.verify
    def check():
        if cancel_token:
            cancel_token.check()
    def error(stage, exc):
        check()
        report['status'] = 'partial'
        report['errors'].append(f'{stage}: {exc}')
    try:
        with memory:
            for index, original in enumerate(candidates):
                check()
                progress(f'{label} 글자 검증 {index+1}/{len(candidates)}', index/total)
                region = dict(original)
                try:
                    crop = verification_crop(image, region)
                    result = inspect_text(crop, model, context, cancel_token)
                    if result.verdict == 'no_text':
                        clearer = ImageOps.autocontrast(crop.convert('RGB'), cutoff=1)
                        clearer = clearer.resize((clearer.width*2, clearer.height*2), Image.Resampling.BICUBIC)
                        confirmation = inspect_text(clearer, model, context, cancel_token)
                        if confirmation.verdict == 'no_text':
                            report['rejected'] += 1
                            continue
                        result = confirmation
                    region['vision_evidence'] = dict(verdict=result.verdict, excerpt=result.text, model=model)
                    report['verified' if result.verdict == 'text' else 'uncertain'] += 1
                except Exception as exc:
                    error('후보 검증', exc)
                    region['vision_evidence'] = dict(verdict='uncertain', error=str(exc), model=model)
                kept.append(region)
            for index, window in enumerate(windows):
                check()
                progress(f'{label} 누락 보완 {index+1}/{len(windows)}', (len(candidates)+index)/total)
                try:
                    found = backend.discover(image.crop(window), separate_vertical_lines, cancel_token)
                    report['scanned_windows'] += 1
                    if found.status != 'ok':
                        raise RuntimeError('이미지를 확실하게 판정하지 못했습니다. 기존 영역을 유지합니다.')
                    if len(found.regions) >= 32:
                        report['status'] = 'partial'
                        report['errors'].append('한 조각에서 영역 응답 한도(32개)에 도달했습니다. 누락 여부를 확인하세요.')
                    for proposal in found.regions:
                        check()
                        proposals = [proposal]
                        if separate_vertical_lines and proposal.direction == 'vertical':
                            from .text_regions import split_vertical_boxes
                            bounds = normalized_box(proposal.bbox, window)
                            columns = split_vertical_boxes([{'bbox': bounds}], np.array(image.convert('RGB')), True)
                            # Convert page-relative split columns back into normalized coordinates.
                            proposals = [proposal.model_copy(update={'bbox': [round(c['bbox'][0]*1000/image.width), round(c['bbox'][1]*1000/image.height), round(c['bbox'][2]*1000/image.width), round(c['bbox'][3]*1000/image.height)]}) for c in columns]
                        for part in proposals:
                            part_window = (0, 0, image.width, image.height) if separate_vertical_lines and proposal.direction == 'vertical' else window
                            candidate = proposal_candidate(image, part, part_window, kept)
                            if candidate is None or covered_ink(image, candidate, kept):
                                continue
                            # A discovery must also look like text when inspected on its own.
                            confirmation = inspect_text(verification_crop(image, candidate), model, context, cancel_token)
                            if confirmation.verdict != 'text':
                                report['uncertain'] += 1
                                continue
                            candidate['vision_evidence']['model'] = model
                            kept.append(candidate)
                            report['recovered'] += 1
                except Exception as exc:
                    error('누락 보완', exc)
            progress(f'{label} 검증 모델 메모리 정리 중', 1.)
    finally:
        release_error = backend.close()
        if release_error:
            report['errors'].append(label+' 메모리 해제: '+release_error)
            report['status'] = 'partial'
        report['memory'] = memory.after_release()
        if backend is not None:
            report['memory'].update(getattr(backend, 'memory', {}))
    check()
    report['seconds'] = round(time.time()-report['started_at'], 2)
    # Physical ink union keeps unique heads/tails. Coordinate containment alone
    # must not discard newly recovered glyphs inside an existing balloon.
    return merge_detections(kept, np.array(image.convert('RGB'))), report
