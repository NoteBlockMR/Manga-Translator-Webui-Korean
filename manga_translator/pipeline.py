"""One page is completely processed before the next page starts."""
from . import models, storage, translation, fonts, voice_prompts
from .geometry import reading_order
from .effects import is_excluded, is_effect


def process_page(session_id, request, progress, previous_context='', cancel_token=None):
    if cancel_token:
        cancel_token.check()
    state = storage.load(session_id)
    full = request.action == 'full'
    explain_now = getattr(request, 'explain_effects', False) and request.action in ('translate', 'full')
    exclude_effects = getattr(request, 'exclude_effects', True) or explain_now or request.action == 'effects'
    if 'exclude_effects' not in state or state['exclude_effects'] != exclude_effects:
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
        detected = models.detect(storage.original(state), request.confidence, request.size, request.detailed, progress,
                                 negative_text=getattr(request, 'negative_text', True),
                                 separate_vertical_lines=getattr(request, 'separate_vertical_lines', False))
        if cancel_token:
            cancel_token.check()
        # Re-analysis can also be undone with Ctrl+Z.
        storage.snapshot_edit(state, label='말풍선 분석')
        state['regions'] = []
        for candidate in detected:
            region = storage.add_region(state, **candidate)
            default_style = getattr(request, 'default_text_style', None)
            if default_style is not None:
                region.update(default_style.model_dump())
        state['regions'] = reading_order(state['regions'])
        state['analysis_complete'] = True
        state['revision'] += 1
        storage.save(state)
    regions = [r for r in state['regions'] if r['enabled'] and
               (request.region_ids is None or r['id'] in request.region_ids)]
    if request.action in ('analyze', 'ocr') or full:
        targets = [r for r in regions if not full or not r['source'].strip()]
        if targets:
            storage.snapshot_edit(state, label='일본어 OCR')
        for index, region in enumerate(targets):
            progress(f'일본어 OCR {index+1}/{len(targets)}', .42 + (.2 if full else .52)*index/max(len(targets), 1))
            groups = storage.ocr_crop_groups(state, region)
            source = '\n'.join(''.join(models.ocr(crop) for crop in group) for group in groups)
            if source != region['source']:
                region['effect_note'] = ''
            region['source'] = source
            region['warning'] = '' if groups else '글자 픽셀이 거의 없습니다. 마스크를 확인하세요.'
            state['revision'] += 1
            storage.save(state)
    if request.action == 'translate' or full:
        if not request.model.strip():
            raise ValueError('Ollama 번역 모델을 선택해 주세요.')
        personality_id = getattr(request, 'personality_id', '')
        nsfw_id = getattr(request, 'nsfw_id', '')
        voice_prompts.instructions(personality_id, nsfw_id)
        models.unload()
        current = '\n'.join(f"{i+1}. {r['source']}" for i, r in enumerate(state['regions']) if r['enabled'] and not is_excluded(state, r))
        context = (f'Character relationships and story notes:\n{getattr(request, "context_note", "")}\n\n'
                   f'Previous page dialogue and translations:\n{previous_context[-3500:]}\n\n'
                   f'Current page Japanese dialogue:\n{current}')
        targets = [r for r in regions if r['source'].strip() and not is_excluded(state, r) and
                   (not request.only_missing or not r['translation'].strip())]
        if targets:
            storage.snapshot_edit(state, label='한국어 번역')
        for index, region in enumerate(targets):
            progress(f'Ollama 한국어 번역 {index+1}/{len(targets)}',
                     (.65 if full else .05) + (.25 if full else .8)*index/max(len(targets), 1))
            region['translation'] = translation.translate(region['source'], request.model, context,
                                                          request.glossary, request.style, getattr(request, 'tone', 'preserve'), cancel_token,
                                                          personality_id=region.get('personality_id') or personality_id,
                                                          nsfw_id=region.get('nsfw_id') or nsfw_id)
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
