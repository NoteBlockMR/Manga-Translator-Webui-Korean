"""Review hints are explainable heuristics, never automatic translation edits."""
import hashlib
import json
import re
import unicodedata

from .effects import is_excluded


def normalized(text):
    return ''.join(unicodedata.normalize('NFKC', text or '').split())


def fingerprint(region, ink_digest='', found=None):
    fields = ('source', 'translation', 'bbox', 'margin', 'expansion', 'ink_mode',
              'writing_mode', 'max_font', 'font_id', 'text_fill', 'color_start', 'color_end', 'gradient_direction', 'warning')
    payload = {key: region.get(key) for key in fields}
    payload['ink'] = ink_digest
    payload['ocr_comparison'] = region.get('ocr_comparison')
    payload['issues'] = found or []
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def issues(state, region, ink_digest='', ink_pixels=None):
    if not region.get('enabled', True) or is_excluded(state, region) or region.get('erase_only'):
        return []
    source, text = region.get('source', '').strip(), region.get('translation', '').strip()
    result = []
    def add(code, message):
        result.append({'code': code, 'message': message})
    if not source:
        add('missing_source', '일본어 원문이 없습니다.')
    if region.get('vision_evidence', {}).get('verdict') == 'uncertain':
        add('uncertain_detection', 'Qwen이 글자 여부를 확정하지 못했습니다. 그림 오감지인지 확인하세요.')
    if ink_pixels is not None and ink_pixels < 8 and not region.get('manual'):
        add('empty_detection', '자동 감지 영역에 글자 픽셀이 거의 없습니다. 제외하거나 다시 분석하세요.')
    if source and not text:
        add('missing_translation', '번역문이 없습니다.')
    if text and (region.get('translated_source', source) != source or region.get('translation_stale')):
        add('stale_translation', '원문 수정 후 번역을 확인해야 합니다.')
    count = len(re.findall(r'[一-龯ぁ-ゖァ-ヺ]', source))
    letters = len(re.findall(r'[가-힣A-Za-z0-9]', text))
    if count >= 12 and text and letters <= max(4, count*.22):
        add('short_translation', '원문에 비해 번역이 매우 짧습니다. 생략 여부를 확인하세요.')
    if re.search(r'[ぁ-ゖァ-ヺ]', text):
        add('japanese_remaining', '번역문에 일본어 가나가 남아 있습니다.')
    warning = region.get('warning', '')
    if warning and warning != '원본 단색 추정':
        add('render_warning', warning)
    comparison = region.get('ocr_comparison') or {}
    if comparison and comparison.get('input_key') == comparison_key(region, ink_digest):
        values = [normalized(item.get('text', '')) for item in comparison.get('results', []) if not item.get('error')]
        accepted = next((item for item in comparison.get('results', []) if item['engine'] == comparison.get('accepted_engine')), {})
        confirmed = bool(accepted.get('text') and normalized(accepted['text']) == normalized(source))
        if len(values) >= 2 and len(set(values)) > 1 and not confirmed:
            add('ocr_disagreement', '두 OCR 모델의 원문이 다릅니다. 비교 결과를 확인하세요.')
        if any(item.get('error') for item in comparison.get('results', [])):
            add('ocr_comparison_error', '일부 OCR 모델에서 비교 결과를 얻지 못했습니다.')
    if text and len(normalized(text)) >= 8:
        others = [other for other in state.get('regions', []) if other['id'] != region['id'] and
                  other.get('enabled', True) and not is_excluded(state, other) and not other.get('erase_only') and
                  normalized(other.get('translation')) == normalized(text) and normalized(other.get('source')) != normalized(source)]
        if others:
            add('repeated_translation', '다른 원문의 영역과 번역이 같습니다. 의도한 반복인지 확인하세요.')
    return result


def comparison_key(region, ink_digest):
    payload = [region.get('bbox'), region.get('text_direction'), region.get('ink_mode'),
               region.get('margin'), region.get('text_bbox'), region.get('color_text_lines'), ink_digest]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def status(state, region, ink_digest, ink_pixels=None):
    found = issues(state, region, ink_digest, ink_pixels)
    key = fingerprint(region, ink_digest, found)
    acknowledged = bool(found and region.get('review_ack') == key)
    comparison = region.get('ocr_comparison')
    return dict(issues=found, acknowledged=acknowledged, pending=bool(found and not acknowledged),
                comparison_stale=bool(comparison and comparison.get('input_key') != comparison_key(region, ink_digest)))
