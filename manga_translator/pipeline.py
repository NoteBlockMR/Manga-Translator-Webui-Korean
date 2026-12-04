"""One page is completely processed before the next page starts."""
from . import models, storage, translation, fonts, voice_prompts
from .geometry import reading_order
from .effects import is_excluded, is_effect
from . import review
from .ppocr_gpu import NoTextDetected, OCRRegionError


def remove_failed_region(state,region,code,message):
    """Remove the failed record, retain original/mask files and an undo snapshot."""
    storage.snapshot_edit(state,label='검출·OCR 실패 영역 삭제')
    state['regions']=[item for item in state['regions'] if item['id']!=region['id']]
    state.setdefault('ocr_report',{}).setdefault('removed',[]).append({
        'id':region['id'],'bbox':region['bbox'],'code':code,'message':str(message)})
    state['revision']+=1
    storage.save(state)


def region_context(state, region, context_note='', previous_context='', separate_vertical_lines=False):
    notes = f'Character relationships and story notes:\n{context_note}\n\n'
    independent = (separate_vertical_lines or state.get('analysis_options', {}).get('separate_vertical_lines', False)) and region.get('text_direction') == 'vertical'
    if independent:
        return notes+'Independent vertical region: translate this target alone. Neighbouring dialogue is intentionally omitted.'
    current = '\n'.join(f"{i+1}. {r['source']}" for i, r in enumerate(state['regions'])
                        if r['id'] != region['id'] and r['enabled'] and not is_excluded(state, r))
    return notes+f'Previous page dialogue and translations:\n{previous_context[-3500:]}\n\nOther current-page Japanese dialogue (reference only):\n{current}'


def process_page(session_id, request, progress, previous_context='', cancel_token=None):
    if cancel_token:
        cancel_token.check()
    state = storage.load(session_id)
    if request.action != 'compare_ocr':
        storage.prune_empty_auto_regions(state)
    default_writing_mode = getattr(request, 'default_writing_mode', None)
    if request.action != 'compare_ocr' and default_writing_mode is not None and state.get('default_writing_mode', 'auto') != default_writing_mode:
        current = state['output_revision'] == state['revision']
        state['default_writing_mode'] = default_writing_mode
        state['revision'] += 1
        if current:
            state['output_revision'] = state['revision']
        storage.save(state)
    full = request.action == 'full'
    explain_now = getattr(request, 'explain_effects', False) and request.action in ('translate', 'full')
    exclude_effects = getattr(request, 'exclude_effects', True) or explain_now or request.action == 'effects'
    if request.action != 'compare_ocr' and ('exclude_effects' not in state or state['exclude_effects'] != exclude_effects):
        storage.snapshot_edit(state, label='효과음 제외 설정 변경')
        state['exclude_effects'] = exclude_effects
        state['revision'] += 1
        storage.save(state)
    if request.action in ('full', 'translate', 'render'):
        font_id = getattr(request, 'font_id', '')
        fonts.resolve_font(font_id)
        if state.get('font_id', '') != font_id:
            storage.snapshot_edit(state, label='페이지 폰트 변경')
            state['font_id'] = font_id
            state['revision'] += 1
            storage.save(state)
    if request.action == 'analyze' or (full and not state['regions'] and not state.get('analysis_complete')):
        progress('말풍선 모델 준비 중', .03)
        assisted = getattr(request, 'vision_assist', False)
        detector_progress = (lambda message, percent: progress(message, percent*.5)) if assisted else progress
        detected = models.detect(storage.original(state), request.confidence, request.size, request.detailed, detector_progress,
                                 negative_text=getattr(request, 'negative_text', True),
                                 separate_vertical_lines=getattr(request, 'separate_vertical_lines', False),
                                 tile_size=getattr(request, 'tile_size', 768), analysis_profile=getattr(request, 'analysis_profile', 'original'))
        vision_report = None
        if assisted:
            from . import vision_assist
            from .paddle_vl import SpottingBackend
            backend = SpottingBackend(getattr(request, 'paddle_memory', 'low'))
            # The detector and vision model never need to be resident together.
            with models.MODEL_LOCK:
                models.unload()
                # Release this job's selected translator before the vision phase;
                # never enumerate and unload unrelated Ollama models.
                if request.model.strip():
                    release_error = vision_assist.unload(request.model)
                    if release_error:
                        raise RuntimeError('번역 모델을 해제하지 못했습니다. '+release_error)
                detected, vision_report = vision_assist.assist(storage.original(state), detected,
                    recover=getattr(request, 'vision_recover', True), context=getattr(request, 'vision_context', 4096),
                    progress=lambda message, percent: progress(message, .2+.2*percent), cancel_token=cancel_token,
                    separate_vertical_lines=getattr(request, 'separate_vertical_lines', False), backend=backend)
        if cancel_token:
            cancel_token.check()
        # Re-analysis can also be undone with Ctrl+Z.
        storage.snapshot_edit(state, label='말풍선 분석')
        state['vision_detection'] = vision_report
        default_style = getattr(request, 'default_text_style', None)
        storage.replace_detected(state, detected, default_style.model_dump() if default_style is not None else None)
        state['analysis_complete'] = True
        state['analysis_options'] = {'separate_vertical_lines': getattr(request, 'separate_vertical_lines', False),
                                     'tile_size': getattr(request, 'tile_size', 768), 'analysis_profile': getattr(request, 'analysis_profile', 'original'),
                                     'vision_assist': assisted, 'vision_backend': 'paddle_vl' if assisted else None}
        state['revision'] += 1
        storage.save(state)
    if request.action != 'compare_ocr':
        storage.refresh_duplicate_flags(state)
    requested_ids = set(request.region_ids) if request.region_ids is not None else None
    if requested_ids is not None:
        requested_ids |= {r['duplicate_of'] for r in state['regions'] if r['id'] in requested_ids and r.get('duplicate_of')}
    regions = [r for r in state['regions'] if r['enabled'] and not r.get('duplicate_of') and
               (requested_ids is None or r['id'] in requested_ids)]
    if request.action == 'compare_ocr':
        storage.snapshot_edit(state, label='두 OCR 원문 비교')
        v6 = getattr(request, 'ocr_engine', 'ppocr_v6_gpu')
        v6 = v6 if v6 in ('ppocr_v6', 'ppocr_v6_gpu') else 'ppocr_v6'
        try:
            for index, region in enumerate(regions):
                results = []
                for engine_index, engine in enumerate((v6, 'manga_ocr')):
                    progress(f'OCR 비교 {index+1}/{len(regions)} · {engine}', .05+.85*(index*2+engine_index)/max(1, len(regions)*2))
                    models.unload()
                    try:
                        groups = storage.ocr_crop_groups(state, region, engine)
                        text = models.read_ocr_groups(groups, engine, getattr(request, 'analysis_profile', 'original'), cancel_token)
                        results.append({'engine': engine, 'text': text, 'error': '' if text.strip() else '원문을 읽지 못했습니다.'})
                    except Exception as exc:
                        if cancel_token:
                            cancel_token.check()
                        results.append({'engine': engine, 'text': '', 'error': str(exc)})
                region['ocr_comparison'] = {'input_key': review.comparison_key(region, storage.mask_digest(state, region)),
                                            'results': results}
                storage.metadata_changed(state)
        finally:
            models.unload()
        return state
    regions = [r for r in regions if not r.get('locked')]
    if request.action in ('analyze', 'ocr') or full:
        targets = [r for r in regions if not full or not r['source'].strip()]
        state['ocr_report']={'target_count':len(targets),'completed':0,'removed':[]}
        page_check=None
        if targets:
            storage.snapshot_edit(state, label='일본어 OCR')
            if getattr(request, 'ocr_engine', 'manga_ocr') in ('hayai', 'paddle_vl'):
                models.unload()
        with models.ocr_scope(getattr(request, 'ocr_engine', 'manga_ocr')):
            for index, region in enumerate(targets):
                progress(f'일본어 OCR {index+1}/{len(targets)}', .42 + (.2 if full else .52)*index/max(len(targets), 1))
                engine = getattr(request, 'ocr_engine', 'manga_ocr')
                if engine=='paddle_vl' and not region.get('manual') and not region.get('ink_manual'):
                    from .text_gate import PageCheck
                    progress(f'PaddleOCR 독립 글자 검출 {index+1}/{len(targets)}', .42 + (.2 if full else .52)*index/max(len(targets),1))
                    if page_check is None:page_check=PageCheck(storage.original(state),cancel_token)
                    evidence=page_check.inspect(region.get('text_bbox') or region['bbox'],cancel_token)
                    if cancel_token:cancel_token.check()
                    region['text_detection']=evidence
                    if not evidence['text']:
                        remove_failed_region(state,region,'no_text','PaddleOCR tiny 검출기가 페이지 문맥에서 글자를 찾지 못했습니다.')
                        continue
                groups = storage.ocr_crop_groups(state, region, engine)
                hint = region.get('text_color_hint') or []
                suspect = (not region.get('manual') and len(hint)==3 and max(hint)-min(hint)<25 and 80<sum(hint)/3<225)
                try:
                    source = models.read_ocr_groups(groups, engine, getattr(request, 'analysis_profile', 'original'), cancel_token,
                        **({'paddle_memory': getattr(request, 'paddle_memory', 'low'), 'paddle_check_text': suspect,
                            'progress_callback':lambda message:progress(f'일본어 OCR {index+1}/{len(targets)} · {message}', .42 + (.2 if full else .52)*index/max(len(targets),1))} if engine == 'paddle_vl' else {}))
                except (NoTextDetected, OCRRegionError) as exc:
                    if cancel_token:cancel_token.check()
                    remove_failed_region(state,region,'no_text' if isinstance(exc,NoTextDetected) else 'ocr_error',str(exc))
                    continue
                if not source.strip():
                    remove_failed_region(state,region,'empty_source','OCR이 빈 원문을 반환했습니다.')
                    continue
                storage.set_source(region, source)
                region['ocr_engine'] = engine
                region['warning'] = '' if groups else '글자 픽셀이 거의 없습니다. 마스크를 확인하세요.'
                state['ocr_report']['completed']+=1
                state['revision'] += 1
                storage.save(state)
        current_ids={item['id'] for item in state['regions']}
        regions=[item for item in regions if item['id'] in current_ids]
        storage.save(state)
    if request.action == 'translate' or full:
        if not request.model.strip():
            raise ValueError('Ollama 번역 모델을 선택해 주세요.')
        personality_id = getattr(request, 'personality_id', '')
        nsfw_id = getattr(request, 'nsfw_id', '')
        voice_prompts.instructions(personality_id, nsfw_id)
        models.unload()
        targets = [r for r in regions if r['source'].strip() and not is_excluded(state, r) and
                   (not request.only_missing or not r['translation'].strip() or storage.translation_is_stale(r))]
        if targets:
            storage.snapshot_edit(state, label='한국어 번역')
        for index, region in enumerate(targets):
            progress(f'Ollama 한국어 번역 {index+1}/{len(targets)}',
                     (.65 if full else .05) + (.25 if full else .8)*index/max(len(targets), 1))
            context = region_context(state, region, getattr(request, 'context_note', ''), previous_context,
                                     getattr(request, 'separate_vertical_lines', False))
            text = translation.translate(region['source'], request.model, context,
                                                          request.glossary, request.style, getattr(request, 'tone', 'preserve'), cancel_token,
                                                          personality_id=region.get('personality_id') or personality_id,
                                                          nsfw_id=region.get('nsfw_id') or nsfw_id)
            storage.bind_translation(region, text)
            state['revision'] += 1
            storage.save(state)
    if request.action == 'effects' or (request.action in ('translate', 'full') and getattr(request, 'explain_effects', False)):
        if not request.model.strip():
            raise ValueError('효과음 해설에 사용할 Ollama 모델을 선택해 주세요.')
        targets = [r for r in regions if is_effect(r) and r['source'].strip() and
                   (request.action == 'effects' or not request.only_missing or not r.get('effect_note', '').strip())]
        if request.action == 'effects' and not targets:
            raise ValueError('효과음으로 지정된 영역의 일본어 원문이 필요합니다. OCR을 먼저 실행하거나 원문을 입력하세요.')
        if targets:
            models.unload()
            storage.snapshot_edit(state, label='효과음 해설')
        for index, region in enumerate(targets):
            progress(f'효과음 해설 {index+1}/{len(targets)}', .91+.03*index/max(1, len(targets)))
            region['effect_note'] = translation.explain_effect(region['source'], request.model, cancel_token)
            state['revision'] += 1
            storage.save(state)
    if request.action in ('translate', 'render', 'full', 'effects'):
        progress('원본 글자 제거와 한국어 조판', .95 if full or request.action == 'effects' or getattr(request, 'explain_effects', False) else .9)
        storage.render(state, lambda message: progress(message, .95), cancel_token)
    return state
