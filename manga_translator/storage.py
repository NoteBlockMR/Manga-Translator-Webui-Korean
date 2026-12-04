import json
import threading
import time
import uuid
import zipfile
import shutil
import re
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import DATA
from .geometry import extract_ink, polygons, reading_order, dark_background
from .rendering import compose_region
from . import folder_workspace
from .effects import is_excluded, exclusion_reason, is_effect
from .color_text import color_seed
from .outlined_text import bright_seed
from .ocr_layout import split_line, vertical_paragraph, horizontal_paragraph
from .color_text import contrast_seed
from . import review

STATE_LOCK = threading.RLock()


def directory(session_id):
    try:
        normalized = str(uuid.UUID(session_id))
    except (ValueError, AttributeError):
        raise FileNotFoundError('작업을 찾을 수 없습니다.')
    path = DATA / normalized
    if not path.is_dir():
        raise FileNotFoundError('작업을 찾을 수 없습니다.')
    return path


def save(state):
    path = directory(state['id']) / 'project.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def load(session_id):
    with STATE_LOCK:
        return json.loads((directory(session_id) / 'project.json').read_text(encoding='utf-8'))


def create(image, filename):
    session_id = str(uuid.uuid4())
    path = DATA / session_id
    path.mkdir()
    (path / 'regions').mkdir()
    image.save(path / 'original.png')
    state = {'id': session_id, 'filename': Path(filename).name, 'width': image.width, 'height': image.height,
             'regions': [], 'revision': 0, 'output_revision': -1, 'exclude_effects': True}
    save(state)
    return state


def original(state):
    with Image.open(directory(state['id']) / 'original.png') as image:
        return image.convert('RGB')


def mask_path(state, region, kind='bubble'):
    return directory(state['id']) / 'regions' / f"{region['id']}_{kind}.png"


def mask(state, region, kind='bubble'):
    with Image.open(mask_path(state, region, kind)) as image:
        return np.array(image.convert('L'))


def output_path(state):
    path = directory(state['id'])
    name = state.get('output_file', '')
    if re.fullmatch(r'outputs/[0-9]+_[0-9a-f]{12}\.png', name) and (path / name).is_file():
        return path / name
    return path / 'translated.png'


def add_region(state, bbox, bubble, confidence=1., refined=False, manual=False, detection_source='model', ink_mode='auto', text_bbox=None, text_direction='', text_color_hint=None, color_text_lines=None, ink_override=None, vision_evidence=None):
    image = original(state)
    x1, y1, x2, y2 = bbox
    crop = np.asarray(image)[y1:y2, x1:x2]
    region = {'id': uuid.uuid4().hex[:12], 'bbox': bbox, 'confidence': confidence, 'refined': refined,
              'manual': manual, 'detection_source': 'manual' if manual else detection_source,
              'source': '', 'translation': '', 'enabled': True,
              'margin': 3, 'expansion': 1, 'max_font': 42, 'font_id': '', 'warning': '', 'text_kind': 'auto',
              'personality_id': '', 'nsfw_id': '', 'text_fill': 'auto',
              'color_start': '#ff4d8d', 'color_end': '#7856ff', 'gradient_direction': 'down',
              'writing_mode': state.get('default_writing_mode', 'auto'), 'speaker': '', 'effect_note': '', 'text_bbox': text_bbox, 'text_direction': text_direction}
    region.update(inpaint_method='auto', erase_only=False, ink_mode=ink_mode,
                  text_color_hint=text_color_hint, color_text_lines=color_text_lines)
    if vision_evidence:
        region['vision_evidence'] = vision_evidence
        if vision_evidence.get('recovered') and vision_evidence.get('kind') == 'effect':
            region['text_kind'] = 'effect'
    Image.fromarray(bubble).save(mask_path(state, region))
    ink = automatic_ink(crop, bubble, region) if ink_override is None else ink_override.copy()
    ink = limit_text_ink(ink, region)
    region['ink_polarity'] = 'light_on_dark' if dark_background(crop, bubble, ink_mode) else 'dark_on_light'
    Image.fromarray(ink).save(mask_path(state, region, 'ink'))
    region['ink_version'] = 2
    image.crop(bbox).save(mask_path(state, region, 'crop'))
    state['regions'].append(region)
    return region


def refresh_ink(state, region):
    if region.get('locked'):
        return
    crop = np.array(original(state).crop(region['bbox']))
    bubble = mask(state, region)
    ink_mode = region.get('ink_mode', 'auto')
    ink = automatic_ink(crop, bubble, region)
    ink = limit_text_ink(ink, region)
    region['ink_polarity'] = 'light_on_dark' if dark_background(crop, bubble, ink_mode) else 'dark_on_light'
    region['ink_manual'] = False
    region['ink_version'] = 2
    Image.fromarray(ink).save(mask_path(state, region, 'ink'))


def automatic_ink(crop, bubble, region):
    if region.get('detection_source') == 'outlined_text':
        from .geometry import safe_mask
        seed = bright_seed(crop)
        radius = 3 + region.get('expansion', 1)
        ink = cv2.dilate(seed, np.ones((2*radius+1,)*2, np.uint8))
        ink[safe_mask(bubble, region.get('margin', 3)) == 0] = 0
        return ink
    if region.get('text_color_hint'):
        seed=color_seed(crop,region['text_color_hint'], soft=True)
        lines=region.get('color_text_lines') or []
        height=float(np.median([b-y for _,y,_,b in lines])) if lines else 16
        radius=max(2,min(12,round(height*.18)+region.get('expansion',1)))
        seed=cv2.dilate(seed,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
        from .geometry import safe_mask
        seed[safe_mask(bubble,region.get('margin',3))==0]=0
        return seed
    return extract_ink(crop,bubble,region.get('margin',3),region.get('expansion',1),polarity=region.get('ink_mode','auto'))


def limit_text_ink(ink, region):
    if not region.get('text_bbox'):
        return ink
    x,y,_,_=region['bbox'];tx,ty,tr,tb=region['text_bbox']
    selected=np.zeros_like(ink)
    padding=6 if region.get('text_color_hint') else 3
    x1,y1,x2,y2=max(0,tx-x-padding),max(0,ty-y-padding),min(ink.shape[1],tr-x+padding),min(ink.shape[0],tb-y+padding)
    selected[y1:y2,x1:x2]=ink[y1:y2,x1:x2]
    return selected


def ensure_ink_polarity(state, region):
    if region.get('locked'):
        return
    """Repair legacy automatic negative masks while preserving painted masks."""
    if region.get('ink_manual'):
        return
    history = directory(state['id']) / 'history' / region['id']
    if any(history.glob('*.npz')):
        return
    if region.get('ink_version', 0) < 2:
        refresh_ink(state, region)
        state['revision'] += 1
        save(state)
        return
    if region.get('ink_polarity'):
        return
    crop = np.array(original(state).crop(region['bbox']))
    if not dark_background(crop, mask(state, region)):
        return
    previous = mask_path(state, region, 'ink')
    preserved = previous.with_name(previous.stem + '_legacy.png')
    if not preserved.exists():
        shutil.copyfile(previous, preserved)
    refresh_ink(state, region)
    state['revision'] += 1
    save(state)


def snapshot_edit(state, region=None, label='편집'):
    """Capture the current rendered result so undo never needs AI inference."""
    history = directory(state['id']) / 'undo'
    history.mkdir(exist_ok=True)
    target = history / f'{time.time_ns()}.zip'
    temporary = target.with_suffix('.pending')
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('project.json', json.dumps(state, ensure_ascii=False))
            archive.writestr('label.txt', label)
            if state.get('output_revision', -1) == state['revision'] and output_path(state).is_file():
                archive.write(output_path(state), 'previous-rendered.png')
            if region is not None:
                for kind in ('bubble', 'ink'):
                    path = mask_path(state, region, kind)
                    archive.write(path, path.name)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    for old in sorted(history.glob('*.zip'))[:-20]:
        old.unlink()


def undo_edit(state):
    history = directory(state['id']) / 'undo'
    snapshots = sorted(history.glob('*.zip'))
    if not snapshots:
        return None
    with zipfile.ZipFile(snapshots[-1]) as archive:
        previous = json.loads(archive.read('project.json'))
        label = archive.read('label.txt').decode('utf-8')
        rendered = archive.read('previous-rendered.png') if 'previous-rendered.png' in archive.namelist() else None
        backup = folder_workspace.backup_before_save(state, directory(state['id']))
        # Archives are generated locally, but still accept only mask basenames.
        import re
        for name in archive.namelist():
            if re.fullmatch(r'[0-9a-f]{12}_(bubble|ink)\.png', name):
                (directory(state['id']) / 'regions' / name).write_bytes(archive.read(name))
    previous['revision'] = state['revision'] + 1
    previous['output_revision'] = -1
    if backup:
        previous['last_backup'] = backup
    if rendered is not None:
        path = directory(state['id'])
        versions = path / 'outputs'
        versions.mkdir(exist_ok=True)
        name = f"{previous['revision']}_{uuid.uuid4().hex[:12]}.png"
        temporary = versions / (name + '.tmp')
        temporary.write_bytes(rendered)
        temporary.replace(versions / name)
        canonical = path / 'translated.tmp.png'
        shutil.copyfile(versions / name, canonical)
        canonical.replace(path / 'translated.png')
        previous['output_file'] = 'outputs/' + name
        folder_workspace.save_translation(previous, path)
        previous['output_revision'] = previous['revision']
    save(previous)
    snapshots[-1].unlink()
    prune_outputs(previous)
    return previous, label


def snapshot_masks(state, region):
    history = directory(state['id']) / 'history' / region['id']
    history.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(history / f'{time.time_ns()}.npz',
                        bubble=mask(state, region), ink=mask(state, region, 'ink'))
    for old in sorted(history.glob('*.npz'))[:-20]:
        old.unlink()


def undo_masks(state, region):
    history = directory(state['id']) / 'history' / region['id']
    snapshots = sorted(history.glob('*.npz'))
    if not snapshots:
        return False
    with np.load(snapshots[-1], allow_pickle=False) as previous:
        for kind in ('bubble', 'ink'):
            Image.fromarray(previous[kind]).save(mask_path(state, region, kind))
    snapshots[-1].unlink()
    return True


def ocr_crop(state, region):
    ensure_ink_polarity(state, region)
    crop = np.array(original(state).crop(region['bbox']))
    ink = mask(state, region, 'ink')
    ys, xs = np.where(ink > 0)
    if len(xs) < 8:
        return None
    bubble = mask(state, region)
    if region.get('detection_source') == 'outlined_text':
        seed = (bright_seed(crop) > 0) & (ink > 0)
        crop = np.full_like(crop, 255)
        crop[seed] = 0
    elif region.get('text_color_hint'):
        seed=(color_seed(crop,region['text_color_hint'], soft=True)>0)&(ink>0)
        crop=np.full_like(crop,255);crop[seed]=0
    elif dark_background(crop, bubble, region.get('ink_mode', 'auto')):
        crop = 255-crop
    from .geometry import safe_mask
    allowed_ink = (ink > 0) & (safe_mask(bubble, region.get('margin', 3)) > 0)
    if not region.get('text_color_hint') and region.get('detection_source') != 'outlined_text':
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
            background = gray[bubble > 0]
            if background.size and np.percentile(background, 80) >= 245:
                # Preserve anti-aliased fine strokes on plain white balloons.
                # Local-contrast binarization can erase the middle of 三.
                crop[~allowed_ink] = 255
            else:
                seed = (contrast_seed(crop) > 0) & allowed_ink
                crop = np.full_like(crop, 255)
                crop[seed] = 0
    else:
        crop[~allowed_ink] = 255
    if region.get('text_bbox'):
        x,y,_,_=region['bbox'];tx,ty,tr,tb=region['text_bbox']
        allowed=np.zeros(crop.shape[:2],bool)
        allowed[max(0,ty-y-2):min(crop.shape[0],tb-y+2),max(0,tx-x-2):min(crop.shape[1],tr-x+2)]=True
        crop[~allowed]=255
    padding = 5
    return Image.fromarray(crop).crop((max(0, int(xs.min())-padding), max(0, int(ys.min())-padding),
                                      min(crop.shape[1], int(xs.max())+padding+1),
                                      min(crop.shape[0], int(ys.max())+padding+1)))


def vl_ocr_crop(state, region):
    """Preserve original low-contrast strokes for the vision-language reader."""
    from .geometry import safe_mask
    rgb = np.array(original(state).crop(region['bbox']))
    allowed = safe_mask(mask(state, region), region.get('margin', 3)) > 0
    if region.get('ink_manual'):
        allowed &= mask(state, region, 'ink') > 0
    if region.get('text_bbox'):
        x,y,_,_ = region['bbox'];tx,ty,tr,tb = region['text_bbox']
        bounds = np.zeros_like(allowed)
        bounds[max(0,ty-y-5):min(rgb.shape[0],tb-y+5),max(0,tx-x-5):min(rgb.shape[1],tr-x+5)] = True
        allowed &= bounds
    if not np.any(allowed):
        return None
    ink = mask(state, region, 'ink') > 0
    background = rgb[allowed & ~ink]
    fill = np.median(background, axis=0).astype(np.uint8) if len(background) else np.median(rgb[allowed],axis=0).astype(np.uint8)
    rgb[~allowed] = fill
    yy,xx = np.nonzero(allowed)
    return Image.fromarray(rgb).crop((max(0,int(xx.min())-5),max(0,int(yy.min())-5),
                                     min(rgb.shape[1],int(xx.max())+6),min(rgb.shape[0],int(yy.max())+6)))


def ocr_crop_groups(state, region, engine='manga_ocr'):
    if engine == 'paddle_vl':
        crop = vl_ocr_crop(state, region)
        return [[crop]] if crop is not None else []
    if engine == 'hayai':
        # These models read whole crops, including vertical columns, in one pass.
        crop = ocr_crop(state, region)
        return [[crop]] if crop is not None else []
    # V6 accepts variable-width line inputs; keep useful context instead of
    # applying MangaOCR's square-input, six-character splits to both models.
    line_aspect = 40 if engine in ('ppocr_v6', 'ppocr_v6_gpu') else 7
    if not region.get('color_text_lines'):
        crop=ocr_crop(state,region)
        if crop is None:
            return []
        direction = region.get('text_direction') or ('vertical' if crop.height > crop.width*1.5 else 'horizontal')
        if direction == 'vertical':
            crops = vertical_paragraph(crop)
        elif direction == 'horizontal':
            crops = horizontal_paragraph(crop, line_aspect)
        else:
            return [[crop]]
        return [crops] if crops else []
    ensure_ink_polarity(state, region)
    original_pixels=np.array(original(state))
    from .geometry import safe_mask
    bx, by, br, bb = region['bbox']
    selected_ink = (mask(state, region, 'ink') > 0) & (safe_mask(mask(state, region), region.get('margin', 3)) > 0)
    groups=[]
    for x,y,r,b in region['color_text_lines']:
        line_x, line_y, line_r, line_b = x, y, r, b
        x,y,r,b=max(0,x-3),max(0,y-3),min(original_pixels.shape[1],r+3),min(original_pixels.shape[0],b+3)
        pixels=original_pixels[y:b,x:r]
        seed=color_seed(pixels,region['text_color_hint'], soft=True)
        # Padding is for OCR whitespace, not another copy of adjacent glyphs.
        allowed = np.zeros(seed.shape, bool)
        allowed[max(0,line_y-y):min(b-y,line_b-y),max(0,line_x-x):min(r-x,line_r-x)] = True
        selected = np.zeros(seed.shape, bool)
        ix, iy, ir, ib = max(x, bx), max(y, by), min(r, br), min(b, bb)
        if ir > ix and ib > iy:
            selected[iy-y:ib-y, ix-x:ir-x] = selected_ink[iy-by:ib-by, ix-bx:ir-bx]
        allowed &= selected
        seed[~allowed] = 0
        if np.count_nonzero(seed) < 8:
            continue
        normalized=np.full_like(pixels,255);normalized[seed>0]=0
        # Very wide lines become unreadable when Manga OCR squashes them into
        # its square input. Split at low-ink columns before resizing.
        crops = split_line(Image.fromarray(normalized), False, line_aspect)
        if crops:groups.append(crops)
    return groups


def ocr_crops(state, region):
    return [crop for group in ocr_crop_groups(state,region) for crop in group]


def prune_outputs(state):
    path = directory(state['id'])
    current = output_path(state)
    files = sorted((file for file in (path / 'outputs').glob('*.png')
                    if re.fullmatch(r'[0-9]+_[0-9a-f]{12}\.png', file.name)), key=lambda file: file.stat().st_mtime_ns)
    for file in files[:-20]:
        if file == current:
            continue
        try:
            file.unlink()
        except OSError:
            pass


def translation_is_stale(region):
    if not region.get('translation', '').strip():
        return False
    if 'translated_source' in region:
        return region['translated_source'] != region.get('source', '')
    return bool(region.get('translation_stale'))


def output_current(state):
    return (state.get('output_revision', -1) >= 0 and state['output_revision'] == state['revision'] and
            not any(r['enabled'] and not is_excluded(state, r) and translation_needs_update(r)
                    for r in state['regions']))


def translation_needs_update(region):
    return not region.get('erase_only', False) and (translation_is_stale(region) or
           bool(region.get('merged_from') and not region.get('translation', '').strip()))


def mask_digest(state, region, ink=None):
    ink = mask(state, region, 'ink') if ink is None else ink
    digest = hashlib.sha256(mask(state, region).tobytes())
    digest.update(ink.tobytes())
    return digest.hexdigest()


def review_status(state, region):
    ink = mask(state, region, 'ink')
    return review.status(state, region, mask_digest(state, region, ink), int(np.count_nonzero(ink)))


def metadata_changed(state):
    current = state['output_revision'] == state['revision']
    state['revision'] += 1
    if current:
        state['output_revision'] = state['revision']
    save(state)


def prune_empty_auto_regions(state):
    """Remove unedited, verifiably empty legacy detections with one undo step."""
    removed = []
    for region in state['regions']:
        if not region.get('enabled', True) or region.get('manual') or region.get('ink_manual') or region.get('locked'):
            continue
        if any(region.get(key, '').strip() for key in ('source', 'translation', 'speaker', 'effect_note', 'personality_id', 'nsfw_id', 'font_id')):
            continue
        if region.get('erase_only') or region.get('text_kind', 'auto') != 'auto' or region.get('text_fill', 'auto') != 'auto' or region.get('writing_mode', 'auto') != 'auto':
            continue
        if region.get('margin', 3) != 3 or region.get('expansion', 1) != 1 or region.get('max_font', 42) != 42:
            continue
        if np.count_nonzero(mask(state, region, 'ink')) >= 8:
            continue
        crop = np.array(original(state).crop(region['bbox']))
        recalculated = limit_text_ink(automatic_ink(crop, mask(state, region), region), region)
        if np.count_nonzero(recalculated) < 8:
            removed.append(region['id'])
    if removed:
        snapshot_edit(state, label='글자 없는 자동 영역 정리 · Ctrl+Z로 복구')
        state['regions'] = [r for r in state['regions'] if r['id'] not in removed]
        state['last_empty_cleanup'] = removed
        state['revision'] += 1
        save(state)
    return removed


def replace_detected(state, candidates, default_style=None):
    """Keep locked records and subtract their masks from new detections."""
    protected = [(r, mask(state, r)) for r in state['regions'] if r.get('locked')]
    state['regions'] = [r for r, _ in protected]
    for original_candidate in candidates:
        candidate = dict(original_candidate)
        x, y, r, b = candidate['bbox']
        bubble = candidate['bubble'].copy()
        clipped = False
        for locked, locked_mask in protected:
            ax, ay, ar, ab = locked['bbox']
            ix, iy, ir, ib = max(x, ax), max(y, ay), min(r, ar), min(b, ab)
            if ir > ix and ib > iy:
                patch = bubble[iy-y:ib-y, ix-x:ir-x]
                block = locked_mask[iy-ay:ib-ay, ix-ax:ir-ax] > 0
                clipped |= bool(np.any(patch[block]))
                patch[block] = 0
        candidate['bubble'] = bubble
        if clipped:
            crop = np.array(original(state).crop(candidate['bbox']))
            ink = candidate.get('ink_override')
            ink = automatic_ink(crop, bubble, candidate) if ink is None else ink.copy()
            ink[bubble == 0] = 0
            if np.count_nonzero(ink) < 8:
                continue
            candidate['ink_override'] = ink
        added = add_region(state, **candidate)
        if default_style:
            added.update(default_style)
    state['regions'] = reading_order(state['regions'])


def set_source(region, source):
    if source != region.get('source', ''):
        if region.get('translation', '').strip():
            region.setdefault('translated_source', region.get('source', ''))
            region['translation_stale'] = True
        region['effect_note'] = ''
    region['source'] = source
    if 'translated_source' in region:
        region['translation_stale'] = bool(region.get('translation', '').strip()) and region['translated_source'] != source


def bind_translation(region, text, origin='ollama'):
    region.update(translation=text, translated_source=region.get('source', ''),
                  translation_stale=False, translation_origin=origin)


def refresh_duplicate_flags(state, merge_partial=True):
    """Exclude copies by physical ink, retaining every region and its edits."""
    previous = {r['id']: r.get('duplicate_of') for r in state['regions']}
    for region in state['regions']:
        region.pop('duplicate_of', None)
    eligible = []
    for region in state['regions']:
        if not region['enabled'] or ((region.get('manual') or region.get('ink_manual')) and not region.get('locked')) or is_excluded(state, region):
            continue
        ink = mask(state, region, 'ink') > 0
        area = int(np.count_nonzero(ink))
        if area >= 8:
            eligible.append((area, region, ink))
    if merge_partial:
        from .overlap import groups, combined
        candidates = [(area, r, ink) for area, r, ink in eligible if not r.get('locked') and not r.get('text_color_hint') and r.get('detection_source') != 'outlined_text']
        additions = []
        for indices in groups([item[1] for item in candidates], [item[2] for item in candidates]):
            items = [candidates[index] for index in indices]
            members = [{**r, 'bubble': mask(state, r)} for _, r, _ in items]
            spec = combined(members, [ink for _, _, ink in items])
            if np.count_nonzero(spec['ink_override']) > max(area for area, _, _ in items):
                additions.append((spec, items))
        if additions:
            snapshot_edit(state, label='부분 중복 영역 통합 · 기존 영역 보관')
            for spec, items in additions:
                primary = max(items, key=lambda item: item[0])[1]
                merged = add_region(state, **spec)
                for field in ('max_font', 'font_id', 'text_fill', 'color_start', 'color_end', 'gradient_direction', 'writing_mode', 'inpaint_method', 'personality_id', 'nsfw_id', 'text_kind'):
                    if field in primary:
                        merged[field] = primary[field]
                merged['merged_from'] = [region['id'] for _, region, _ in items]
            state['regions'] = reading_order(state['regions'])
            state['revision'] += 1
            save(state)
            refresh_duplicate_flags(state, merge_partial=False)
            return
    kept = []
    for area, region, ink in sorted(eligible, key=lambda item: (not item[1].get('locked', False), -item[0])):
        x, y, r, b = region['bbox']
        for _, other, other_ink in kept:
            if region.get('locked'):
                break
            ax, ay, ar, ab = other['bbox']
            ix, iy, ir, ib = max(x, ax), max(y, ay), min(r, ar), min(b, ab)
            if ir <= ix or ib <= iy:
                continue
            shared = np.count_nonzero(ink[iy-y:ib-y, ix-x:ir-x] & other_ink[iy-ay:ib-ay, ix-ax:ir-ax])
            if shared >= area*.95:
                region['duplicate_of'] = other['id']
                break
        if not region.get('duplicate_of'):
            kept.append((area, region, ink))
    if previous != {r['id']: r.get('duplicate_of') for r in state['regions']}:
        state['revision'] += 1
        save(state)


def needs_ai_render(state):
    refresh_duplicate_flags(state)
    return any(region.get('inpaint_method', 'telea') == 'lama' and region['enabled'] and
               not is_excluded(state, region) and (region['translation'].strip() or region.get('erase_only', False))
               for region in state['regions'])


def render(state, progress=lambda message: None, cancel_token=None):
    refresh_duplicate_flags(state)
    original_pixels = np.array(original(state))
    output = original_pixels.copy()
    for region in state['regions']:
        if cancel_token:
            cancel_token.check()
        region['warning'] = ''
        if region.get('merged_from') and not region['source'].strip() and not region.get('duplicate_of'):
            region['warning'] = '겹친 영역을 통합하고 이전 영역을 보관했습니다. 원클릭 번역으로 OCR과 번역을 다시 실행하세요.'
        if not region['enabled'] or is_excluded(state, region) or (not region['translation'].strip() and not region.get('erase_only', False)):
            continue
        if translation_is_stale(region) and not region.get('erase_only', False):
            region['warning'] = '원문이 변경되어 기존 번역을 표시하지 않습니다. 재번역하거나 한국어 번역문을 수정하세요.'
            continue
        ensure_ink_polarity(state, region)
        x1, y1, x2, y2 = region['bbox']
        crop, warning = compose_region(output[y1:y2, x1:x2], mask(state, region),
                                       mask(state, region, 'ink'), region['translation'],
                                       region['margin'], region['max_font'], region.get('font_id') or (region.get('locked_page_font', '') if region.get('locked') else state.get('font_id', '')),
                                       text_fill=region.get('text_fill', 'auto'),
                                       color_start=region.get('color_start', '#ff4d8d'),
                                       color_end=region.get('color_end', '#7856ff'),
                                       gradient_direction=region.get('gradient_direction', 'down'),
                                       writing_mode=region.get('writing_mode', 'auto'), text_direction=region.get('text_direction', ''),
                                       reference_rgb=original_pixels[y1:y2, x1:x2],
                                       inpaint_method=region.get('inpaint_method', 'auto'),
                                       erase_only=region.get('erase_only', False), fill_progress=progress, cancel_token=cancel_token,
                                       polarity=region.get('ink_mode', 'auto'))
        output[y1:y2, x1:x2] = crop
        region['warning'] = warning
    if cancel_token:
        cancel_token.check()
    path = directory(state['id'])
    backup = folder_workspace.backup_before_save(state, path)
    if backup:
        state['last_backup'] = backup
    versions = path / 'outputs'
    versions.mkdir(exist_ok=True)
    filename = f"{state['revision']}_{uuid.uuid4().hex[:12]}.png"
    temporary = versions / (filename + '.tmp')
    Image.fromarray(output).save(temporary, format='PNG')
    temporary.replace(versions / filename)
    canonical = path / 'translated.tmp.png'
    shutil.copyfile(versions / filename, canonical)
    canonical.replace(path / 'translated.png')
    state['output_file'] = f'outputs/{filename}'
    folder_workspace.save_translation(state, path)
    state['output_revision'] = state['revision']
    save(state)
    # Versioned browser images avoid replacing a file while a browser reads it.
    # Only generated display-cache files are pruned; original/backup files remain.
    prune_outputs(state)


def public(state):
    base = f"/files/{state['id']}"
    result = dict(state)
    result['translation_pending'] = any(r['enabled'] and not is_excluded(state, r) and translation_needs_update(r) for r in state['regions'])
    result['undo_count'] = len(list((directory(state['id']) / 'undo').glob('*.zip')))
    result['original_url'] = f'{base}/original.png'
    rendered = output_path(state).relative_to(directory(state['id'])).as_posix()
    result['output_url'] = f"{base}/{rendered}?v={state['output_revision']}" if state['output_revision'] >= 0 else None
    result['regions'] = []
    visible_number = 0
    for i, region in enumerate(state['regions']):
        if not region.get('duplicate_of'):
            visible_number += 1
        item = dict(region)
        item['translation_stale'] = translation_is_stale(region)
        item['review'] = review_status(state, region)
        item['text_kind'] = region.get('text_kind', 'auto')
        item['is_effect'] = is_effect(region)
        item['exclusion_reason'] = exclusion_reason(state, region)
        item['translation_excluded'] = bool(item['exclusion_reason'])
        x1, y1, *_ = region['bbox']
        item.update({'number': i+1 if region.get('duplicate_of') else visible_number, 'polygons': polygons(mask(state, region), (x1, y1)),
                     'ink_pixels': int(np.count_nonzero(mask(state, region, 'ink'))),
                     'crop_url': f"{base}/regions/{region['id']}_crop.png",
                     'bubble_url': f"{base}/regions/{region['id']}_bubble.png?v={state['revision']}",
                     'ink_url': f"{base}/regions/{region['id']}_ink.png?v={state['revision']}"})
        result['regions'].append(item)
    return result
