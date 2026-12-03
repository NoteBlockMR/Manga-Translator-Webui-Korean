from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_translator import storage, pipeline
from manga_translator.effects import is_excluded
from manga_translator.config import font_path


def page(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image = Image.new('RGB', (500, 260), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path(), 24)
    for x in (70, 340):
        draw.text((x, 80), 'ABC', font=font, fill='black')
    state = storage.create(image, 'repeat.png')
    for box in ([20, 20, 220, 240], [20, 20, 220, 240], [280, 20, 480, 240]):
        r = storage.add_region(state, box, np.full((220, 200), 255, np.uint8))
        r['source'] = '明日は晴れです。'
    storage.save(state)
    return state


def request(action='translate', only_missing=True):
    return SimpleNamespace(action=action, model='stub', region_ids=None, only_missing=only_missing,
                           font_id='', exclude_effects=False, glossary='', style='', tone='preserve')


def test_saved_duplicate_ink_is_translated_once_but_identical_dialogue_elsewhere_is_kept(tmp_path, monkeypatch):
    state = page(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(pipeline.models, 'unload', lambda: None)
    monkeypatch.setattr(pipeline.translation, 'translate', lambda text, *a, **k: calls.append(text) or '내일은 맑습니다.')
    result = pipeline.process_page(state['id'], request(), lambda *a: None)
    assert len(result['regions']) == 3 and len(calls) == 2
    assert result['regions'][1]['duplicate_of'] == result['regions'][0]['id']
    assert not result['regions'][2].get('duplicate_of')
    assert is_excluded(result, result['regions'][1])
    # A later full/render pass must not increment the revision just by planning.
    revision = result['revision']
    storage.refresh_duplicate_flags(result)
    assert result['revision'] == revision


def test_duplicate_flags_recover_when_owner_is_disabled_and_leave_manual_masks_alone(tmp_path, monkeypatch):
    state = page(tmp_path, monkeypatch)
    storage.refresh_duplicate_flags(state)
    state['regions'][0]['enabled'] = False
    storage.refresh_duplicate_flags(state)
    assert not state['regions'][1].get('duplicate_of')
    state['regions'][0].update(enabled=True, ink_manual=True)
    storage.refresh_duplicate_flags(state)
    assert not any(r.get('duplicate_of') for r in state['regions'])


def test_source_change_hides_stale_translation_and_only_missing_refreshes_it(tmp_path, monkeypatch):
    state = page(tmp_path, monkeypatch)
    state['regions'] = [state['regions'][0]]
    r = state['regions'][0]
    storage.bind_translation(r, '예전 원문의 번역입니다.')
    storage.set_source(r, '今日は雨です。')
    storage.save(state)
    storage.render(state)
    assert storage.translation_is_stale(r)
    assert np.array_equal(np.array(Image.open(storage.output_path(state))), np.array(storage.original(state)))
    assert '원문이 변경' in r['warning']
    calls = []
    monkeypatch.setattr(pipeline.models, 'unload', lambda: None)
    monkeypatch.setattr(pipeline.translation, 'translate', lambda text, *a, **k: calls.append(text) or '오늘은 비가 옵니다.')
    result = pipeline.process_page(state['id'], request(), lambda *a: None)
    assert calls == ['今日は雨です。']
    assert not storage.translation_is_stale(result['regions'][0])
    assert result['regions'][0]['translation'] == '오늘은 비가 옵니다.'


def test_pipeline_context_excludes_current_target_and_duplicate_records(tmp_path, monkeypatch):
    state = page(tmp_path, monkeypatch)
    state['regions'][2]['source'] = '青い船は明日出発します。'
    storage.save(state)
    seen = []
    monkeypatch.setattr(pipeline.models, 'unload', lambda: None)
    def translate(text, model, context, *args, **kwargs):
        seen.append((text, context));return '번역.'
    monkeypatch.setattr(pipeline.translation, 'translate', translate)
    pipeline.process_page(state['id'], request(), lambda *a: None)
    assert len(seen) == 2
    for text, context in seen:
        assert text not in context


def test_a_failed_translation_does_not_replace_the_previous_saved_text(tmp_path, monkeypatch):
    import pytest
    state = page(tmp_path, monkeypatch)
    state['regions'] = [state['regions'][0]]
    storage.bind_translation(state['regions'][0], '보존할 번역.')
    storage.save(state)
    monkeypatch.setattr(pipeline.models, 'unload', lambda: None)
    def fail(*args, **kwargs):
        raise RuntimeError('stream incomplete')
    monkeypatch.setattr(pipeline.translation, 'translate', fail)
    with pytest.raises(RuntimeError):
        pipeline.process_page(state['id'], request(only_missing=False), lambda *a: None)
    assert storage.load(state['id'])['regions'][0]['translation'] == '보존할 번역.'


def test_restoring_the_translated_source_restores_translation_validity():
    region = {'source': '原文A', 'translation': ''}
    storage.bind_translation(region, 'A의 번역')
    storage.set_source(region, '原文B')
    assert storage.translation_is_stale(region)
    storage.set_source(region, '原文A')
    assert not storage.translation_is_stale(region) and not region['translation_stale']


def test_independent_vertical_mode_omits_other_dialogue_even_after_reload():
    first = {'id': 'first', 'source': 'ただこの女はそれを楽し', 'enabled': True, 'text_direction': 'vertical'}
    second = {'id': 'second', 'source': 'んでいるらしく俺は日常', 'enabled': True, 'text_direction': 'vertical'}
    state = {'regions': [first, second], 'analysis_options': {'separate_vertical_lines': True}}
    context = pipeline.region_context(state, second, '友達なので反말', '前の翻訳を繰り返さない')
    assert first['source'] not in context and second['source'] not in context
    assert '前の翻訳' not in context and '友達' in context
    assert 'Independent vertical' in context
