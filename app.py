import io
import json
import logging
import threading
import subprocess
import sys
import os
import uuid
import warnings
import zipfile
import tempfile
from pathlib import Path
from starlette.background import BackgroundTask
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from manga_translator import config, models, storage, translation, library, pipeline, fonts
from manga_translator.geometry import reading_order, refine_bubble, safe_mask
from manga_translator.cancellation import CancelToken, JobCancelled
from manga_translator.effects import is_excluded, is_effect
from manga_translator import voice_prompts, comic_archives, exporting
from manga_translator import review

app = FastAPI(title='만화 번역툴', version='0.6.13')
app.mount('/static', StaticFiles(directory=config.ROOT / 'static'), name='static')
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='manga')
jobs = {}
cancel_tokens = {}
job_lock = threading.RLock()
folder_picker_lock = threading.Lock()
cbz_download_lock = threading.Lock()
cbz_downloads = {}
Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS


@app.exception_handler(FileNotFoundError)
async def not_found(_, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=404, content={'detail': str(exc)})


def assert_idle(session_id):
    with job_lock:
        if any((j['session_id'] == session_id or session_id in j.get('session_ids', []))
               and j['status'] in ('queued', 'running', 'cancelling') for j in jobs.values()):
            raise HTTPException(409, '이 페이지를 처리 중입니다. 완료 후 수정해 주세요.')


def render_without_ai(state):
    if not storage.needs_ai_render(state):
        storage.render(state)


def region_by_id(state, region_id):
    region = next((r for r in state['regions'] if r['id'] == region_id), None)
    if region is None:
        raise HTTPException(404, '말풍선 영역을 찾을 수 없습니다.')
    return region


@app.get('/')
def home():
    return FileResponse(config.ROOT / 'static/index.html')


@app.get('/reader')
def reader():
    return FileResponse(config.ROOT / 'static/reader.html')


@app.get('/api/reader/{session_id}')
def reader_page(session_id: str):
    with storage.STATE_LOCK:
        state = storage.load(session_id)
        current = storage.output_current(state)
        base = f'/files/{state["id"]}'
        rendered = storage.output_path(state).relative_to(storage.directory(state['id'])).as_posix()
        return {'id': state['id'], 'filename': state['filename'], 'width': state['width'], 'height': state['height'],
                'original_url': base+'/original.png', 'output_url': f'{base}/{rendered}' if current else None,
                'output_current': current, 'regions': [{key: region.get(key, '') for key in
                    ('id', 'bbox', 'source', 'translation', 'enabled', 'speaker', 'effect_note', 'erase_only', 'duplicate_of')} | {
                        'translation_excluded': is_excluded(state, region), 'is_effect': is_effect(region),
                        'translation_stale': storage.translation_is_stale(region)} for region in state['regions']]}


@app.get('/api/status')
def status():
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    return {'version': app.version, 'gpu': gpu, 'torch': torch.__version__, 'hip': torch.version.hip,
            'ollama': translation.available_models()}


@app.get('/api/voice-presets')
def voice_presets():
    return voice_prompts.catalog()


@app.get('/api/sessions')
def sessions():
    results = []
    for path in sorted(config.DATA.glob('*/project.json'), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            state = json.loads(path.read_text(encoding='utf-8'))
            item = {k: state[k] for k in ('id', 'filename', 'width', 'height')}
            item.update(folder_root=state.get('folder_root') or state.get('collection_id', ''),
                        collection_name=state.get('collection_name', ''),
                        archive_order=state.get('archive_order', 0),
                        source_relative_path=state.get('source_relative_path', state['filename']),
                        output_current=storage.output_current(state))
            results.append(item)
        except (ValueError, KeyError):
            continue
    return results


class FolderScan(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    recursive: bool = True


class LocalImage(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    folder: str = Field(min_length=1, max_length=4096)


class FolderPicker(BaseModel):
    initial_path: str = Field(default='', max_length=4096)


@app.post('/api/folders/pick')
def pick_folder(request: FolderPicker):
    if not folder_picker_lock.acquire(blocking=False):
        raise HTTPException(409, '폴더 선택 창이 이미 열려 있습니다.')
    try:
        initial = config.ROOT / 'mangalist'
        if request.initial_path.strip():
            try:
                initial = library.folder_path(request.initial_path)
            except (ValueError, OSError):
                pass
        if not initial.is_dir():
            initial = config.ROOT
        result = subprocess.run([sys.executable, str(config.ROOT / 'scripts/select_folder.py'), str(initial)],
                                capture_output=True, text=True, encoding='utf-8', check=True,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        selected = json.loads(result.stdout)['path']
        return {'path': str(library.folder_path(selected)) if selected else None}
    except Exception as exc:
        raise HTTPException(503, '폴더 선택 창을 열 수 없습니다. 경로 직접 입력을 이용하세요.') from exc
    finally:
        folder_picker_lock.release()


@app.get('/api/folders/default')
def default_folder():
    return {'path': str(config.ROOT / 'mangalist')}


@app.get('/api/fonts')
def list_fonts():
    return {'fonts': fonts.list_fonts(refresh=True)}


@app.post('/api/fonts')
async def upload_font(file: UploadFile = File(...)):
    data = await file.read(config.MAX_UPLOAD + 1)
    if len(data) > config.MAX_UPLOAD:
        raise HTTPException(413, '폰트 파일은 40MB 이하로 올려 주세요.')
    try:
        return fonts.add_font(data, file.filename or '')
    except (OSError, ValueError, StopIteration) as exc:
        raise HTTPException(400, f'폰트를 읽을 수 없습니다. {exc}') from exc


@app.post('/api/folders/scan')
def scan_folder(request: FolderScan):
    try:
        return library.scan(request.path, request.recursive)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post('/api/folders/import-image')
def import_local_image(request: LocalImage):
    try:
        return library.import_image(request.path, request.folder, assert_idle)
    except (ValueError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post('/api/sessions/{session_id}/undo')
def undo_edit(session_id: str):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        restored = storage.undo_edit(state)
        if restored is None:
            raise HTTPException(409, '되돌릴 편집이 없습니다.')
        previous, label = restored
        result = storage.public(previous)
        result['undo_label'] = label
        before = {region['id'] for region in state['regions']}
        restored_region = next((region['id'] for region in previous['regions'] if region['id'] not in before), None)
        if restored_region:
            result['selected_id'] = restored_region
        return result


@app.post('/api/upload')
async def upload(file: UploadFile = File(...)):
    data = await file.read(config.MAX_UPLOAD + 1)
    if len(data) > config.MAX_UPLOAD:
        raise HTTPException(413, '이미지는 40MB 이하로 올려 주세요.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            if image.format not in ('PNG', 'JPEG', 'WEBP'):
                raise ValueError('PNG, JPG, WEBP 이미지를 사용해 주세요.')
            if image.width * image.height > config.MAX_PIXELS:
                raise ValueError('이미지는 4천만 픽셀 이하로 올려 주세요.')
            image = ImageOps.exif_transpose(image)
            if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
                rgba = image.convert('RGBA')
                background = Image.new('RGBA', rgba.size, 'white')
                image = Image.alpha_composite(background, rgba).convert('RGB')
            else:
                image = image.convert('RGB')
            image.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise HTTPException(400, f'이미지를 열 수 없습니다. {exc}') from exc
    with storage.STATE_LOCK:
        return storage.public(storage.create(image, file.filename or 'page.png'))


@app.post('/api/archives/import')
def upload_archive(file: UploadFile = File(...)):
    if Path(file.filename or '').suffix.lower() not in ('.zip', '.cbz'):
        raise HTTPException(400, 'ZIP 또는 CBZ 만화책을 선택하세요.')
    try:
        return comic_archives.import_archive(file.file, file.filename, assert_idle)
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post('/api/demo')
def demo():
    return storage.public(storage.create(Image.open(config.ROOT / 'examples/demo.png').convert('RGB'), 'demo.png'))


@app.get('/api/sessions/{session_id}')
def session(session_id: str):
    with storage.STATE_LOCK:
        return storage.public(storage.load(session_id))


class RegionEdit(BaseModel):
    confirm_translation: bool = False
    source: str | None = Field(default=None, max_length=20000)
    translation: str | None = Field(default=None, max_length=40000)
    enabled: bool | None = None
    margin: int | None = Field(default=None, ge=1, le=16)
    expansion: int | None = Field(default=None, ge=0, le=4)
    max_font: int | None = Field(default=None, ge=10, le=80)
    font_id: str | None = Field(default=None, max_length=64)
    text_kind: Literal['auto', 'dialogue', 'effect'] | None = None
    personality_id: str | None = Field(default=None, max_length=64)
    nsfw_id: str | None = Field(default=None, max_length=64)
    text_fill: Literal['auto', 'solid', 'gradient'] | None = None
    color_start: str | None = Field(default=None, pattern=r'^#[0-9a-fA-F]{6}$')
    color_end: str | None = Field(default=None, pattern=r'^#[0-9a-fA-F]{6}$')
    gradient_direction: Literal['down', 'up', 'right', 'left', 'down_right', 'up_left', 'down_left', 'up_right'] | None = None
    writing_mode: Literal['auto', 'horizontal', 'vertical', 'vertical_rl'] | None = None
    speaker: str | None = Field(default=None, max_length=80)
    effect_note: str | None = Field(default=None, max_length=1000)
    inpaint_method: Literal['auto', 'background', 'telea', 'lama'] | None = None
    erase_only: bool | None = None
    ink_mode: Literal['auto', 'dark_on_light', 'light_on_dark'] | None = None


@app.patch('/api/sessions/{session_id}/regions/{region_id}')
def edit_region(session_id: str, region_id: str, edit: RegionEdit, render: bool = False, page_font: str | None = None):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        region = region_by_id(state, region_id)
        changes = edit.model_dump(exclude_none=True)
        confirm_translation = changes.pop('confirm_translation', False)
        if region.get('locked') and (confirm_translation or any(region.get(key) != value for key, value in changes.items())):
            raise HTTPException(409, '잠긴 영역입니다. 잠금을 해제한 뒤 수정하세요.')
        for kind in ('personality', 'nsfw'):
            if kind + '_id' in changes:
                try:
                    voice_prompts.selected(kind, changes[kind + '_id'])
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
        if 'font_id' in changes:
            try:
                fonts.resolve_font(changes['font_id'])
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        if page_font is not None:
            try:
                fonts.resolve_font(page_font)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        font_changed = page_font is not None and state.get('font_id', '') != page_font
        if not font_changed and not confirm_translation and not any(region.get(key) != value for key, value in changes.items()):
            if render and state['output_revision'] != state['revision']:
                render_without_ai(state)
            return storage.public(state)
        storage.snapshot_edit(state, region, '대사·영역 설정 수정')
        image_fields = {'source', 'translation', 'enabled', 'margin', 'expansion', 'max_font', 'font_id',
                        'text_kind', 'text_fill', 'color_start', 'color_end', 'gradient_direction',
                        'writing_mode', 'inpaint_method', 'erase_only', 'ink_mode'}
        image_changed = font_changed or confirm_translation or any(key in image_fields and region.get(key, 'auto' if key == 'ink_mode' else None) != value for key, value in changes.items())
        output_was_current = state['output_revision'] == state['revision']
        mask_settings_changed = any(key in changes and region.get(key, 'auto' if key == 'ink_mode' else None) != changes[key] for key in ('margin', 'expansion', 'ink_mode'))
        if page_font is not None:
            state['font_id'] = page_font
        if 'source' in changes and changes['source'] != region['source'] and changes.get('effect_note', region.get('effect_note', '')) == region.get('effect_note', ''):
            changes['effect_note'] = ''
        if 'source' in changes:
            storage.set_source(region, changes['source'])
        translation_changed = 'translation' in changes and changes['translation'] != region['translation']
        region.update(changes)
        if translation_changed or confirm_translation:
            storage.bind_translation(region, region['translation'], 'manual')
        if mask_settings_changed:
            storage.refresh_ink(state, region)
        state['revision'] += 1
        if output_was_current and not image_changed:
            state['output_revision'] = state['revision']
        storage.save(state)
        if render and state['output_revision'] != state['revision']:
            render_without_ai(state)
        return storage.public(state)


@app.delete('/api/sessions/{session_id}/regions/{region_id}')
def delete_region(session_id: str, region_id: str):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        region = region_by_id(state, region_id)
        if region.get('locked'):
            raise HTTPException(409, '잠긴 영역은 삭제할 수 없습니다. 먼저 잠금을 해제하세요.')
        storage.snapshot_edit(state, label='말풍선 삭제')
        state['regions'] = [r for r in state['regions'] if r['id'] != region_id]
        state['revision'] += 1
        storage.save(state)
        render_without_ai(state)
        return storage.public(state)


class Rectangle(BaseModel):
    bbox: tuple[int, int, int, int]
    writing_mode: Literal['auto', 'horizontal', 'vertical', 'vertical_rl'] | None = None


@app.post('/api/sessions/{session_id}/regions')
def manual_region(session_id: str, rect: Rectangle):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        a, b, c, d = rect.bbox
        x1, x2 = sorted((max(0, min(state['width'], a)), max(0, min(state['width'], c))))
        y1, y2 = sorted((max(0, min(state['height'], b)), max(0, min(state['height'], d))))
        if x2-x1 < 12 or y2-y1 < 12:
            raise HTTPException(400, '영역을 가로·세로 12픽셀 이상 지정해 주세요.')
        crop = np.array(storage.original(state).crop((x1, y1, x2, y2)))
        initial = np.zeros(crop.shape[:2], np.uint8)
        initial[2:-2, 2:-2] = 255
        bubble, refined = refine_bubble(crop, initial)
        storage.snapshot_edit(state, label='말풍선 추가')
        region = storage.add_region(state, [x1, y1, x2, y2], bubble, manual=True, refined=refined)
        if rect.writing_mode is not None:
            region['writing_mode'] = rect.writing_mode
        state['regions'] = reading_order(state['regions'])
        state['revision'] += 1
        storage.save(state)
        result = storage.public(state)
        result['selected_id'] = region['id']
        return result


class Stroke(BaseModel):
    kind: str = 'bubble'
    erase: bool = False
    radius: int = Field(default=8, ge=1, le=80)
    points: list[tuple[int, int]] = Field(min_length=1, max_length=2000)


@app.post('/api/sessions/{session_id}/regions/{region_id}/mask')
def paint_mask(session_id: str, region_id: str, stroke: Stroke):
    if stroke.kind not in ('bubble', 'ink'):
        raise HTTPException(400, '잘못된 마스크 종류입니다.')
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        region = region_by_id(state, region_id)
        current = storage.mask(state, region, stroke.kind)
        if region.get('locked'):
            raise HTTPException(409, '잠긴 영역의 마스크는 수정할 수 없습니다.')
        storage.snapshot_edit(state, region, '마스크 수정')
        storage.snapshot_masks(state, region)
        x1, y1, *_ = region['bbox']
        points = np.clip(np.array(stroke.points, dtype=np.int64) - [x1, y1], -100000, 100000).astype(np.int32)
        value = 0 if stroke.erase else 255
        for point in points:
            cv2.circle(current, tuple(point), stroke.radius, value, -1)
        if len(points) > 1:
            cv2.polylines(current, [points], False, value, stroke.radius * 2)
        if stroke.kind == 'ink':
            current[safe_mask(storage.mask(state, region), region['margin']) == 0] = 0
            region['ink_manual'] = True
        Image.fromarray(current).save(storage.mask_path(state, region, stroke.kind))
        if stroke.kind == 'bubble':
            storage.refresh_ink(state, region)
            region['refined'] = False
        state['revision'] += 1
        storage.save(state)
        return storage.public(state)


@app.post('/api/sessions/{session_id}/regions/{region_id}/undo-mask')
def undo_mask(session_id: str, region_id: str):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        region = region_by_id(state, region_id)
        if region.get('locked'):
            raise HTTPException(409, '잠긴 영역의 마스크는 변경할 수 없습니다.')
        if not storage.undo_masks(state, region):
            raise HTTPException(409, '되돌릴 마스크 수정이 없습니다.')
        state['revision'] += 1
        storage.save(state)
        return storage.public(state)


@app.post('/api/sessions/{session_id}/regions/{region_id}/rebuild-ink')
def rebuild_ink(session_id: str, region_id: str):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        region = region_by_id(state, region_id)
        if region.get('locked'):
            raise HTTPException(409, '잠긴 영역의 마스크는 다시 계산할 수 없습니다.')
        storage.snapshot_edit(state, region, '글자 마스크 다시 계산')
        storage.refresh_ink(state, region)
        state['revision'] += 1
        storage.save(state)
        render_without_ai(state)
        return storage.public(state)


class TextStyle(BaseModel):
    text_fill: Literal['auto', 'solid', 'gradient'] = 'auto'
    color_start: str = Field(default='#14161c', pattern=r'^#[0-9a-fA-F]{6}$')
    color_end: str = Field(default='#7856ff', pattern=r'^#[0-9a-fA-F]{6}$')
    gradient_direction: Literal['down', 'up', 'right', 'left', 'down_right', 'up_left', 'down_left', 'up_right'] = 'down'


class ApplyTextStyle(TextStyle):
    region_ids: list[str] | None = None


@app.post('/api/sessions/{session_id}/text-style')
def apply_text_style(session_id: str, edit: ApplyTextStyle):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        if edit.region_ids is not None:
            for region_id in edit.region_ids:
                region_by_id(state, region_id)
        targets = [region for region in state['regions'] if not region.get('locked') and (edit.region_ids is None or region['id'] in edit.region_ids)]
        changes = edit.model_dump(exclude={'region_ids'})
        if any(any(region.get(key) != value for key, value in changes.items()) for region in targets):
            storage.snapshot_edit(state, label='글자색 변경')
            for region in targets:
                region.update(changes)
            state['revision'] += 1
            storage.save(state)
        if state['output_revision'] != state['revision']:
            render_without_ai(state)
        return storage.public(state)


class LayoutEdit(BaseModel):
    writing_mode: Literal['auto', 'horizontal', 'vertical', 'vertical_rl']
    region_ids: list[str] | None = None


@app.post('/api/sessions/{session_id}/layout')
def apply_layout(session_id: str, edit: LayoutEdit):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        if edit.region_ids is not None:
            for region_id in edit.region_ids:
                region_by_id(state, region_id)
        targets = [r for r in state['regions'] if not r.get('locked') and (edit.region_ids is None or r['id'] in edit.region_ids)]
        if state.get('default_writing_mode', 'auto') != edit.writing_mode or any(r.get('writing_mode', 'auto') != edit.writing_mode for r in targets):
            storage.snapshot_edit(state, label='가로·세로 출력 방향 변경')
            for region in targets:
                region['writing_mode'] = edit.writing_mode
            state['default_writing_mode'] = edit.writing_mode
            state['revision'] += 1
            storage.save(state)
        if state['output_revision'] != state['revision']:
            render_without_ai(state)
        return storage.public(state)


class JobRequest(BaseModel):
    action: str
    confidence: float = Field(default=.3, ge=.1, le=.95)
    size: int = Field(default=1024, ge=640, le=1536)
    detailed: bool = True
    model: str = ''
    region_ids: list[str] | None = None
    glossary: str = Field(default='', max_length=2000)
    style: str = Field(default='자연스러운 만화 대사', max_length=200)
    only_missing: bool = True
    font_id: str = Field(default='', max_length=64)
    tone: Literal['preserve', 'casual', 'polite'] = 'preserve'
    context_note: str = Field(default='', max_length=4000)
    exclude_effects: bool = True
    negative_text: bool = True
    separate_vertical_lines: bool = False
    personality_id: str = Field(default='', max_length=64)
    nsfw_id: str = Field(default='', max_length=64)
    explain_effects: bool = False
    default_text_style: TextStyle | None = None
    default_writing_mode: Literal['auto', 'horizontal', 'vertical', 'vertical_rl'] | None = None
    tile_size: Literal[512, 768, 1024, 1280] = 768
    analysis_profile: Literal['original', 'jpg_light', 'jpg_small'] = 'original'
    vision_assist: bool = False
    vision_backend: Literal['paddle_vl'] = 'paddle_vl'
    vision_recover: bool = True
    paddle_memory: Literal['low', 'balanced'] = 'low'
    vision_context: Literal[4096, 8192] = 4096
    ocr_engine: Literal['ppocr_v6_gpu', 'ppocr_v6', 'manga_ocr', 'hayai', 'paddle_vl'] = 'ppocr_v6_gpu'


def run_job(job_id, request):
    job = jobs[job_id]
    token = cancel_tokens[job_id]

    def progress(message, percent):
        token.check()
        with job_lock:
            job.update(message=message, progress=round(percent, 3))

    try:
        with job_lock:
            job['status'] = 'running'
        token.check()
        context = library.previous_context(storage.load(job['session_id']))
        result = pipeline.process_page(job['session_id'], request, progress, context, token)
        removed = len((result.get('ocr_report') or {}).get('removed', [])) if request.action in ('analyze','ocr','full') else 0
        with job_lock:
            job.update(status='done', message=f'완료 · 검출/OCR 실패 영역 {removed}개 삭제' if removed else '완료', progress=1,
                       removed_regions=removed)
    except JobCancelled:
        with job_lock:
            job.update(status='cancelled', message='취소했습니다. 완료된 대사와 저장 결과는 보관됩니다.')
    except Exception as exc:
        logging.exception('Job failed: %s', job_id)
        with job_lock:
            job.update(status='error', message=str(exc), progress=1)


@app.post('/api/sessions/{session_id}/jobs')
def start_job(session_id: str, request: JobRequest):
    if request.action not in ('analyze', 'ocr', 'translate', 'render', 'full', 'effects', 'compare_ocr'):
        raise HTTPException(400, '지원하지 않는 작업입니다.')
    if request.action in ('full', 'translate', 'effects') and not request.model.strip():
        raise HTTPException(400, 'Ollama 번역 모델을 선택해 주세요.')
    with storage.STATE_LOCK, job_lock:
        state = storage.load(session_id)
        assert_idle(session_id)
        if request.region_ids is not None:
            for region_id in request.region_ids:
                region_by_id(state, region_id)
        job_id = uuid.uuid4().hex
        jobs[job_id] = {'id': job_id, 'session_id': session_id, 'status': 'queued',
                        'message': '처리 대기 중', 'progress': 0}
        cancel_tokens[job_id] = CancelToken()
        executor.submit(run_job, job_id, request)
        return dict(jobs[job_id])


class BatchRequest(JobRequest):
    action: str = 'full'
    session_ids: list[str] = Field(min_length=1, max_length=5000)


def run_batch(job_id, request):
    job = jobs[job_id]
    token = cancel_tokens[job_id]
    with job_lock:
        job['status'] = 'running'
    failures = []
    previous_context = ''
    previous_group = None
    for index, session_id in enumerate(job['session_ids']):
        with job_lock:
            job.update(current_session_id=session_id, current_index=index+1)
        def progress(message, percent):
            token.check()
            with job_lock:
                job.update(message=f'{index+1}/{len(job["session_ids"])}페이지 · {message}',
                           progress=round((index + min(.99, max(0, percent))) / len(job['session_ids']), 4))
        try:
            progress('순차 번역 시작', 0)
            page = storage.load(session_id)
            group = page.get('folder_root') or page.get('collection_id') or ''
            if group != previous_group:
                previous_context = ''
            previous_group = group
            finished = pipeline.process_page(session_id, request, progress, previous_context, token)
            previous_context = '\n'.join(f"{r['source']} => {r['translation']}" for r in finished['regions'] if r['enabled'] and not is_excluded(finished, r) and not storage.translation_is_stale(r))
            with job_lock:
                job['completed'] += 1
        except JobCancelled:
            with job_lock:
                job.update(status='cancelled', errors=failures,
                           message=f'취소했습니다. 완료된 {job["completed"]}페이지와 현재 페이지의 저장된 대사는 보관됩니다.')
            return
        except Exception as exc:
            logging.exception('Batch page failed: %s', session_id)
            previous_context = ''
            failures.append({'session_id': session_id, 'error': str(exc)})
        with job_lock:
            job['processed'] = index + 1
    with job_lock:
        job.update(status='error' if failures else 'done', progress=1, errors=failures,
                   message=f'전체 {len(job["session_ids"])}페이지 중 {job["completed"]}개 완료 · 실패 {len(failures)}개')


@app.post('/api/batch/jobs')
def start_batch(request: BatchRequest):
    if request.action != 'full' or request.region_ids is not None:
        raise HTTPException(400, '전체 번역은 페이지 전체를 순서대로 처리합니다.')
    if not request.model.strip():
        raise HTTPException(400, 'Ollama 번역 모델을 선택해 주세요.')
    with storage.STATE_LOCK, job_lock:
        states = [storage.load(session_id) for session_id in dict.fromkeys(request.session_ids)]
        states.sort(key=library.page_order)
        for state in states:
            assert_idle(state['id'])
        ordered_ids = [state['id'] for state in states]
        job_id = uuid.uuid4().hex
        jobs[job_id] = {'id': job_id, 'session_id': ordered_ids[0], 'session_ids': ordered_ids,
                        'kind': 'batch', 'status': 'queued', 'message': '파일명 숫자 순서로 처리 대기 중',
                        'progress': 0, 'processed': 0, 'completed': 0, 'errors': []}
        cancel_tokens[job_id] = CancelToken()
        executor.submit(run_batch, job_id, request)
        return dict(jobs[job_id])


class PageList(BaseModel):
    session_ids: list[str] = Field(min_length=1, max_length=5000)


@app.post('/api/review')
def review_pages(request: PageList):
    rows = []
    with storage.STATE_LOCK:
        for sid in dict.fromkeys(request.session_ids):
            state = storage.load(sid)
            number = 0
            for region in state['regions']:
                if region.get('duplicate_of'):
                    continue
                number += 1
                status = storage.review_status(state, region)
                if status['issues']:
                    rows.append(dict(session_id=sid, filename=state['filename'], region_id=region['id'], number=number,
                                     source=region['source'], translation=region['translation'], locked=region.get('locked', False), **status))
    return {'items': rows, 'pending': sum(r['pending'] for r in rows), 'acknowledged': sum(r['acknowledged'] for r in rows)}


class RegionLock(BaseModel):
    locked: bool


@app.post('/api/sessions/{session_id}/regions/{region_id}/lock')
def lock_region(session_id: str, region_id: str, edit: RegionLock):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        region = region_by_id(state, region_id)
        if bool(region.get('locked')) != edit.locked:
            from manga_translator.effects import exclusion_reason
            before_exclusion = exclusion_reason(state, region)
            before_font = region.get('font_id') or (region.get('locked_page_font', '') if region.get('locked') else state.get('font_id', ''))
            storage.snapshot_edit(state, label='영역 잠금' if edit.locked else '영역 잠금 해제')
            if edit.locked:
                region['locked_exclusion'] = exclusion_reason(state, region)
                region['locked_page_font'] = state.get('font_id', '')
                region['locked'] = True
            else:
                region['locked'] = False
                region.pop('locked_exclusion', None)
            after_font = region.get('font_id') or (region.get('locked_page_font', '') if region.get('locked') else state.get('font_id', ''))
            if before_font != after_font or before_exclusion != exclusion_reason(state, region):
                state['revision'] += 1
                storage.save(state)
                render_without_ai(state)
            else:
                storage.metadata_changed(state)
        return storage.public(state)


class ReviewAcknowledgement(BaseModel):
    acknowledged: bool


@app.post('/api/sessions/{session_id}/regions/{region_id}/review')
def acknowledge_review(session_id: str, region_id: str, edit: ReviewAcknowledgement):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        region = region_by_id(state, region_id)
        storage.snapshot_edit(state, label='검수 확인 상태 변경')
        if edit.acknowledged:
            region['review_ack'] = review.fingerprint(region, storage.mask_digest(state, region), storage.review_status(state, region)['issues'])
        else:
            region.pop('review_ack', None)
        storage.metadata_changed(state)
        return storage.public(state)


class OCRChoice(BaseModel):
    engine: Literal['ppocr_v6', 'ppocr_v6_gpu', 'manga_ocr']


@app.post('/api/sessions/{session_id}/regions/{region_id}/ocr-choice')
def choose_ocr_result(session_id: str, region_id: str, edit: OCRChoice):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        region = region_by_id(state, region_id)
        if region.get('locked'):
            raise HTTPException(409, '잠금을 해제한 뒤 OCR 원문을 적용하세요.')
        comparison = region.get('ocr_comparison') or {}
        if comparison.get('input_key') != review.comparison_key(region, storage.mask_digest(state, region)):
            raise HTTPException(409, '이미지 마스크나 설정이 바뀌었습니다. OCR 비교를 다시 실행하세요.')
        result = next((r for r in comparison.get('results', []) if r['engine'] == edit.engine), None)
        if not result or result.get('error') or not result.get('text', '').strip():
            raise HTTPException(400, '적용할 수 있는 OCR 결과가 없습니다.')
        storage.snapshot_edit(state, label='비교한 OCR 원문 적용')
        storage.set_source(region, result['text'])
        region['ocr_engine'] = edit.engine
        comparison['accepted_engine'] = edit.engine
        state['revision'] += 1
        storage.save(state)
        render_without_ai(state)
        return storage.public(state)


class ExportPicker(BaseModel):
    kind: Literal['folder', 'zip']
    initial_path: str = Field(default='', max_length=4096)


class ExportPages(PageList):
    kind: Literal['folder', 'zip']
    path: str = Field(min_length=1, max_length=4096)
    overwrite: bool = False


@app.post('/api/batch/export/pick')
def pick_export(request: ExportPicker):
    if not folder_picker_lock.acquire(blocking=False):
        raise HTTPException(409, '다른 경로 선택 창이 이미 열려 있습니다.')
    try:
        initial = request.initial_path.strip() or str(config.ROOT)
        result = subprocess.run([sys.executable, str(config.ROOT/'scripts/select_export.py'), request.kind, initial],
            capture_output=True, text=True, encoding='utf-8', check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        return json.loads(result.stdout)
    except Exception as exc:
        raise HTTPException(503, '저장 위치 선택 창을 열 수 없습니다. Python Tcl/Tk 설치 상태를 확인하세요.') from exc
    finally:
        folder_picker_lock.release()


@app.post('/api/batch/export')
def export_to_path(request: ExportPages):
    with storage.STATE_LOCK:
        states = [storage.load(sid) for sid in dict.fromkeys(request.session_ids)]
        for state in states:
            assert_idle(state['id'])
        try:
            return exporting.export_pages(states, request.path, request.kind, request.overwrite)
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc


@app.post('/api/batch/download')
def download_batch(request: PageList):
    with storage.STATE_LOCK:
        states = sorted((storage.load(sid) for sid in dict.fromkeys(request.session_ids)), key=library.page_order)
        output = io.BytesIO()
        skipped = []
        used = set()
        written = 0
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
            from pathlib import PurePosixPath
            for state in states:
                assert_idle(state['id'])
                if not storage.output_current(state):
                    skipped.append({'file': state.get('source_relative_path', state['filename']),
                                    'reason': '번역 결과가 없거나 수정 후 갱신되지 않았습니다.'})
                    continue
                relative = PurePosixPath(state.get('source_relative_path', state['filename']))
                if relative.is_absolute() or '..' in relative.parts:
                    relative = PurePosixPath(state['filename'])
                name = str(relative.with_name(relative.stem + '_ko.png'))
                if name.casefold() in used:
                    name = str(relative.with_name(relative.stem + '_' + state['id'][:8] + '_ko.png'))
                used.add(name.casefold())
                archive.write(storage.output_path(state), name)
                written += 1
            archive.writestr('_summary.json', json.dumps({'saved': written, 'skipped': skipped}, ensure_ascii=False, indent=2))
        if not written:
            raise HTTPException(409, '저장할 번역 결과가 없습니다. 먼저 원클릭 번역을 실행하세요.')
        return Response(output.getvalue(), media_type='application/zip',
                        headers={'Content-Disposition': 'attachment; filename="manga-translated.zip"'})


def build_cbz(request: PageList):
    with storage.STATE_LOCK:
        states = sorted((storage.load(sid) for sid in dict.fromkeys(request.session_ids)), key=library.page_order)
        for state in states:
            assert_idle(state['id'])
            if not storage.output_current(state):
                raise HTTPException(409, 'CBZ는 선택한 모든 페이지의 최신 번역본이 필요합니다. 먼저 전체 번역 또는 미리보기를 갱신하세요.')
        descriptor, name = tempfile.mkstemp(suffix='.cbz')
        os.close(descriptor)
        target = Path(name)
        try:
            with zipfile.ZipFile(target, 'w', zipfile.ZIP_STORED) as archive:
                for index, state in enumerate(states, 1):
                    archive.write(storage.output_path(state), f'{index:05d}.png')
            return target
        except Exception:
            target.unlink(missing_ok=True)
            raise


def cbz_response(target):
    return FileResponse(target, media_type='application/vnd.comicbook+zip', filename='manga-translated.cbz',
                        background=BackgroundTask(target.unlink, missing_ok=True))


@app.post('/api/batch/cbz')
def download_cbz(request: PageList):
    return cbz_response(build_cbz(request))


def expire_cbz(token):
    with cbz_download_lock:
        item = cbz_downloads.pop(token, None)
    if item:
        item[0].unlink(missing_ok=True)


@app.post('/api/batch/cbz/prepare')
def prepare_cbz(request: PageList):
    target = build_cbz(request)
    token = uuid.uuid4().hex
    timer = threading.Timer(600, expire_cbz, args=(token,))
    timer.daemon = True
    with cbz_download_lock:
        cbz_downloads[token] = target, timer
    timer.start()
    return {'download_url': f'/api/cbz-downloads/{token}'}


@app.get('/api/cbz-downloads/{token}')
def retrieve_cbz(token: str):
    with cbz_download_lock:
        item = cbz_downloads.pop(token, None)
    if item is None:
        raise HTTPException(404, '다운로드가 만료되었습니다. CBZ 저장을 다시 눌러 주세요.')
    target, timer = item
    timer.cancel()
    return cbz_response(target)


@app.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    with job_lock:
        if job_id not in jobs:
            raise HTTPException(404, '작업을 찾을 수 없습니다.')
        return dict(jobs[job_id])


@app.post('/api/jobs/{job_id}/cancel')
def cancel_job(job_id: str):
    with job_lock:
        if job_id not in jobs:
            raise HTTPException(404, '작업을 찾을 수 없습니다.')
        job = jobs[job_id]
        if job['status'] in ('done', 'error', 'cancelled'):
            return dict(job)
        job.update(status='cancelling', message='취소 요청 중 · 현재 GPU 연산의 안전한 종료를 기다립니다.')
        token = cancel_tokens[job_id]
    token.cancel()
    with job_lock:
        return dict(job)


@app.get('/files/{session_id}/{filename:path}')
def file(session_id: str, filename: str):
    path = storage.directory(session_id)
    if filename in ('original.png', 'translated.png'):
        target = path / filename
    else:
        import re
        if not (re.fullmatch(r'regions/[0-9a-f]{12}_(bubble|ink|crop)\.png', filename)
                or re.fullmatch(r'outputs/[0-9]+_[0-9a-f]{12}\.png', filename)):
            raise HTTPException(404)
        target = path / filename
    if not target.is_file():
        raise HTTPException(404)
    return FileResponse(target, headers={'Cache-Control': 'no-cache'})


@app.get('/api/sessions/{session_id}/download')
def download(session_id: str):
    state = storage.load(session_id)
    if not storage.output_current(state):
        raise HTTPException(409, '미리보기를 갱신한 뒤 저장해 주세요.')
    return FileResponse(storage.output_path(state), media_type='image/png',
                        filename=f"{state['filename'].rsplit('.', 1)[0]}_ko.png")


@app.get('/api/sessions/{session_id}/export')
def export(session_id: str):
    with storage.STATE_LOCK:
        assert_idle(session_id)
        state = storage.load(session_id)
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
            path = storage.directory(session_id)
            archive.write(path / 'project.json', 'project.json')
            archive.write(path / 'original.png', 'original.png')
            if storage.output_path(state).exists():
                archive.write(storage.output_path(state), 'translated.png')
            for region in state['regions']:
                for kind in ('bubble', 'ink', 'crop'):
                    target = storage.mask_path(state, region, kind)
                    archive.write(target, f'regions/{target.name}')
        return Response(output.getvalue(), media_type='application/zip',
                        headers={'Content-Disposition': f'attachment; filename="manga-{session_id}.zip"'})
