from types import SimpleNamespace
import hashlib
import numpy as np
import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

import app as server
from manga_translator import storage, config, pipeline, models, review
from scripts.overlap_fixture import fixture_font


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr(models, 'unload', lambda: None)
    image = Image.new('RGB', (350, 300), 'white')
    draw = ImageDraw.Draw(image)
    draw.text((25, 40), 'ここにも沢山生命体が', font=fixture_font(20), fill='black')
    draw.text((200, 180), '明日の朝', font=fixture_font(20), fill='black')
    state = storage.create(image, 'page.png')
    region = storage.add_region(state, [10, 10, 180, 140], np.full((130, 170), 255, np.uint8), text_direction='horizontal')
    region['source'] = 'ここにも沢山生命体が住んでるみたいだね'
    storage.bind_translation(region, '연소가?')
    storage.render(state)
    with TestClient(server.app) as client:
        yield client, state, region


def test_review_acknowledgement_expires_after_text_or_mask_change(work):
    client, state, region = work
    base = f"/api/sessions/{state['id']}/regions/{region['id']}"
    report = client.post('/api/review', json={'session_ids': [state['id'], state['id']]}).json()
    assert report['pending'] == 1 and report['items'][0]['issues'][0]['code'] == 'short_translation'
    result = client.post(base+'/review', json={'acknowledged': True}).json()
    assert result['regions'][0]['review']['acknowledged'] and result['revision'] == result['output_revision']
    client.post(base+'/mask', json={'kind': 'ink', 'points': [[50, 50]], 'radius': 3})
    assert client.post('/api/review', json={'session_ids': [state['id']]}).json()['pending'] == 1
    client.post(base+'/review', json={'acknowledged': True})
    client.patch(base, json={'translation': '연소인가?'})
    assert client.post('/api/review', json={'session_ids': [state['id']]}).json()['pending'] == 1


def test_review_ignores_real_repetition_disabled_effects_and_erase_only():
    first = {'id': 'a', 'enabled': True, 'source': '明日は駅で待っています', 'translation': '내일 역에서 기다릴게.'}
    second = dict(first, id='b')
    state = {'regions': [first, second]}
    assert not review.issues(state, first)
    second['source'] = '昨日は公園に行きました'
    assert 'repeated_translation' in {i['code'] for i in review.issues(state, first)}
    for field in ('erase_only', 'duplicate_of'):
        assert not review.issues(state, dict(first, **{field: True}))
    assert not review.issues(state, dict(first, enabled=False))
    assert not review.issues({'exclude_effects': True}, dict(first, text_kind='effect'))


def test_new_cross_region_issue_reopens_previous_acknowledgement():
    first = {'id': 'a', 'enabled': True, 'source': '明日は駅で待っています', 'translation': '내일 역에서 기다릴게요. カナ'}
    second = dict(first, id='b', translation='다른 번역입니다.', source='昨日は公園に行きました')
    state = {'regions': [first, second]}
    first['review_ack'] = review.fingerprint(first, 'mask', review.issues(state, first))
    assert review.status(state, first, 'mask')['acknowledged']
    second['translation'] = first['translation']
    assert review.status(state, first, 'mask')['pending']


def test_compare_is_read_only_and_choice_invalidates_old_translation(work, monkeypatch):
    client, state, region = work
    before = storage.load(state['id'])
    calls = []
    def read(groups, engine, *args):
        calls.append(engine)
        return 'ここにも沢山生命体が住んでるみたいだね' if engine == 'ppocr_v6' else 'ここにも生命体が住んでるみたいだね'
    monkeypatch.setattr(models, 'read_ocr_groups', read)
    request = SimpleNamespace(action='compare_ocr', ocr_engine='ppocr_v6', region_ids=None, exclude_effects=True)
    after = pipeline.process_page(state['id'], request, lambda *args: None)
    assert calls == ['ppocr_v6', 'manga_ocr']
    assert after['regions'][0]['source'] == before['regions'][0]['source']
    assert after['regions'][0]['translation'] == before['regions'][0]['translation']
    assert after['revision'] == after['output_revision']
    assert 'ocr_disagreement' in {i['code'] for i in storage.public(after)['regions'][0]['review']['issues']}
    base = f"/api/sessions/{state['id']}/regions/{region['id']}"
    result = client.post(base+'/ocr-choice', json={'engine': 'manga_ocr'}).json()
    assert result['regions'][0]['translation_stale']
    assert result['regions'][0]['translation'] == '연소가?'
    assert 'ocr_disagreement' not in {i['code'] for i in result['regions'][0]['review']['issues']}
    client.post(base+'/mask', json={'kind': 'ink', 'points': [[50, 50]], 'radius': 3})
    assert client.post(base+'/ocr-choice', json={'engine': 'ppocr_v6'}).status_code == 409


def test_one_ocr_error_is_visible_and_does_not_erase_existing_text(work, monkeypatch):
    client, state, region = work
    def read(groups, engine, *args):
        if engine == 'manga_ocr':
            raise RuntimeError('fixture OCR failure')
        return '読むことができます'
    monkeypatch.setattr(models, 'read_ocr_groups', read)
    result = pipeline.process_page(state['id'], SimpleNamespace(action='compare_ocr', ocr_engine='ppocr_v6', region_ids=None), lambda *a: None)
    assert result['regions'][0]['source'] == region['source']
    assert result['regions'][0]['ocr_comparison']['results'][1]['error'] == 'fixture OCR failure'


def test_new_comparison_evidence_reopens_an_acknowledged_review(work, monkeypatch):
    client, state, region = work
    base = f"/api/sessions/{state['id']}/regions/{region['id']}"
    client.post(base+'/review', json={'acknowledged': True})
    monkeypatch.setattr(models, 'read_ocr_groups', lambda groups, engine, *a: '新しい文字です' if engine == 'ppocr_v6' else '異なる文字です')
    result = pipeline.process_page(state['id'], SimpleNamespace(action='compare_ocr', ocr_engine='ppocr_v6', region_ids=None), lambda *a: None)
    assert storage.public(result)['regions'][0]['review']['pending']


def test_comparison_cancel_preserves_original_and_propagates(work, monkeypatch):
    from manga_translator.cancellation import CancelToken, JobCancelled
    client, state, region = work
    token = CancelToken()
    def read(*args):
        token.cancel()
        token.check()
    monkeypatch.setattr(models, 'read_ocr_groups', read)
    with pytest.raises(JobCancelled):
        pipeline.process_page(state['id'], SimpleNamespace(action='compare_ocr', ocr_engine='ppocr_v6', region_ids=None), lambda *a: None, cancel_token=token)
    assert storage.load(state['id'])['regions'][0]['translation'] == '연소가?'


def test_colored_row_ocr_obeys_a_manually_erased_ink_mask(work):
    client, state, region = work
    saved = storage.load(state['id'])
    region = saved['regions'][0]
    region.update(ink_manual=True, text_color_hint=[20, 20, 20], color_text_lines=[[20, 35, 178, 70]])
    Image.new('L', (170, 130), 0).save(storage.mask_path(saved, region, 'ink'))
    assert storage.ocr_crop_groups(saved, region, 'ppocr_v6') == []


def test_locked_region_keeps_effective_font_and_unlock_renders_a_changed_page_font(work, monkeypatch):
    client, state, region = work
    base = f"/api/sessions/{state['id']}/regions/{region['id']}"
    client.post(base+'/lock', json={'locked': True})
    monkeypatch.setattr(server.fonts, 'resolve_font', lambda *a: 'fixture font')
    calls = []
    def compose(rgb, bubble, ink, text, margin, max_font, font_id, **kwargs):
        calls.append(font_id)
        return rgb.copy(), ''
    monkeypatch.setattr(storage, 'compose_region', compose)
    result = client.patch(base+'?page_font=changed&render=true', json={})
    assert result.status_code == 200 and calls[-1] == ''
    calls.clear()
    assert client.post(base+'/lock', json={'locked': False}).status_code == 200
    assert calls == ['changed']


def test_review_acknowledgement_expires_when_only_the_bubble_mask_changes(work):
    client, state, region = work
    base = f"/api/sessions/{state['id']}/regions/{region['id']}"
    client.post(base+'/review', json={'acknowledged': True})
    saved = storage.load(state['id'])
    bubble = storage.mask(saved, saved['regions'][0])
    bubble[0:2, 0:2] = 0
    Image.fromarray(bubble).save(storage.mask_path(saved, saved['regions'][0]))
    assert storage.public(saved)['regions'][0]['review']['pending']


def test_lock_guards_manual_and_bulk_edits_but_can_be_reviewed_and_unlocked(work):
    client, state, region = work
    base = f"/api/sessions/{state['id']}/regions/{region['id']}"
    result = client.post(base+'/lock', json={'locked': True}).json()
    assert result['regions'][0]['locked'] and result['revision'] == result['output_revision']
    assert client.patch(base, json={'translation': '덮어쓰기'}).status_code == 409
    assert client.delete(base).status_code == 409
    assert client.post(base+'/mask', json={'points': [[40, 40]]}).status_code == 409
    assert client.post(base+'/undo-mask').status_code == 409
    assert client.post(base+'/rebuild-ink').status_code == 409
    client.post(f"/api/sessions/{state['id']}/layout", json={'writing_mode': 'vertical'})
    client.post(f"/api/sessions/{state['id']}/text-style", json={'text_fill': 'solid', 'color_start': '#ffffff'})
    saved = storage.load(state['id'])['regions'][0]
    assert saved['writing_mode'] == region['writing_mode'] and saved['text_fill'] == region['text_fill']
    assert client.post(base+'/review', json={'acknowledged': True}).status_code == 200
    client.post(base+'/lock', json={'locked': False})
    assert client.patch(base, json={'translation': '여기에도 많이 살고 있네.'}).status_code == 200


def test_reanalysis_and_forced_retranslation_preserve_locked_record_and_masks(work, monkeypatch):
    client, state, region = work
    base = f"/api/sessions/{state['id']}/regions/{region['id']}"
    client.post(base+'/lock', json={'locked': True})
    before = storage.load(state['id'])['regions'][0]
    masks = [storage.mask(state, region, kind).tobytes() for kind in ('bubble', 'ink')]
    monkeypatch.setattr(models, 'detect', lambda *a, **k: [
        {'bbox': [10, 10, 180, 140], 'bubble': np.full((130, 170), 255, np.uint8)},
        {'bbox': [180, 150, 340, 280], 'bubble': np.full((130, 160), 255, np.uint8)}])
    monkeypatch.setattr(models, 'read_ocr_groups', lambda *args: '明日の朝')
    req = SimpleNamespace(action='analyze', region_ids=None, confidence=.3, size=1024, detailed=False, exclude_effects=False)
    after = pipeline.process_page(state['id'], req, lambda *a: None)
    assert len(after['regions']) == 2
    locked = next(r for r in after['regions'] if r['id'] == region['id'])
    assert locked['source'] == before['source'] and locked['translation'] == before['translation']
    assert [storage.mask(after, locked, kind).tobytes() for kind in ('bubble', 'ink')] == masks
    calls = []
    monkeypatch.setattr(pipeline.translation, 'translate', lambda text, *a, **k: calls.append(text) or '내일 아침')
    req.action, req.model, req.font_id, req.only_missing, req.glossary, req.style = 'translate', 'stub', '', False, '', ''
    after = pipeline.process_page(state['id'], req, lambda *a: None)
    assert calls == ['明日の朝']
    assert next(r for r in after['regions'] if r['id'] == region['id'])['translation'] == '연소가?'
