import io
import json
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as server
from manga_translator import config, storage


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    monkeypatch.setattr(config, 'DATA', tmp_path)
    with TestClient(server.app) as instance:
        yield instance


def create_page(client):
    output = io.BytesIO()
    image = Image.new('RGB', (240, 320), 'white')
    image.save(output, format='PNG')
    response = client.post('/api/upload', files={'file': ('test.png', output.getvalue(), 'image/png')})
    assert response.status_code == 200
    return response.json()


def test_clean_erase_repairs_old_automatic_mask_and_preserves_original(client):
    rgb = np.full((120, 100, 3), 255, np.uint8)
    rgb[15:45, 12:88] = 0
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format='PNG')
    page = client.post('/api/upload', files={'file': ('thick.png', stream.getvalue(), 'image/png')}).json()
    base = f"/api/sessions/{page['id']}"
    region = client.post(base+'/regions', json={'bbox': [0, 0, 100, 120]}).json()['regions'][0]
    state = storage.load(page['id'])
    state['regions'][0]['ink_version'] = 1
    storage.save(state)
    Image.new('L', (100, 120), 0).save(storage.mask_path(state, region, 'ink'))
    response = client.patch(base+f"/regions/{region['id']}?render=true",
                            json={'inpaint_method': 'background', 'erase_only': True, 'text_kind': 'dialogue'})
    assert response.status_code == 200
    state = storage.load(page['id'])
    assert state['regions'][0]['ink_version'] == 2
    assert np.all(np.array(Image.open(storage.output_path(state))) == 255)
    assert np.array_equal(np.array(storage.original(state)), rgb)


def test_legacy_mask_upgrade_keeps_manually_painted_masks(client):
    page = create_page(client)
    region = client.post(f"/api/sessions/{page['id']}/regions", json={'bbox': [20, 20, 200, 250]}).json()['regions'][0]
    state = storage.load(page['id'])
    region = state['regions'][0]
    region.update(ink_manual=True, ink_version=1)
    painted = np.zeros((230, 180), np.uint8)
    painted[40:50, 40:50] = 255
    Image.fromarray(painted).save(storage.mask_path(state, region, 'ink'))
    storage.ensure_ink_polarity(state, region)
    assert np.array_equal(storage.mask(state, region, 'ink'), painted)
    assert region['ink_version'] == 1


def test_top_text_color_applies_to_selection_or_page_and_can_be_undone(client):
    page = create_page(client)
    base = f"/api/sessions/{page['id']}"
    for box in ([20, 20, 100, 140], [120, 20, 220, 140]):
        assert client.post(base+'/regions', json={'bbox': box}).status_code == 200
    before = client.get(base).json()
    first, second = before['regions']
    result = client.post(base+'/text-style', json={'text_fill': 'solid', 'color_start': '#ffffff', 'region_ids': [first['id']]}).json()
    assert result['regions'][0]['color_start'] == '#ffffff'
    assert result['regions'][1]['text_fill'] == 'auto'
    result = client.post(base+'/text-style', json={'text_fill': 'gradient', 'color_start': '#ff0000', 'color_end': '#0000ff', 'gradient_direction': 'right'}).json()
    assert all(r['text_fill'] == 'gradient' and r['gradient_direction'] == 'right' for r in result['regions'])
    restored = client.post(base+'/undo').json()
    assert restored['regions'][0]['text_fill'] == 'solid'
    assert restored['regions'][1]['text_fill'] == 'auto'
    assert client.post(base+'/text-style', json={'color_start': 'invalid'}).status_code == 422
    assert client.post(base+'/text-style', json={'region_ids': ['missing']}).status_code == 404


def test_new_analysis_inherits_default_text_color_without_changing_existing_regions(client, monkeypatch):
    from manga_translator import pipeline
    page = create_page(client)
    monkeypatch.setattr(pipeline.models, 'detect', lambda *args, **kwargs: [
        {'bbox': [20, 20, 200, 280], 'bubble': np.full((260, 180), 255, np.uint8)}])
    # This white fixture exercises style inheritance, not OCR recognition.
    monkeypatch.setattr(pipeline.models, 'read_ocr_groups', lambda *args: '元の文字')
    request = server.JobRequest(action='analyze', default_text_style={'text_fill': 'solid', 'color_start': '#ffffff'})
    result = pipeline.process_page(page['id'], request, lambda *args: None)
    assert result['regions'][0]['color_start'] == '#ffffff'
    assert result['regions'][0]['text_fill'] == 'solid'


def test_long_source_and_translation_can_be_saved_without_four_thousand_character_limit(client):
    page = create_page(client)
    base = f"/api/sessions/{page['id']}"
    region = client.post(base+'/regions', json={'bbox': [20, 20, 200, 250]}).json()['regions'][0]
    source, translated = '長い本文。'*1000, '긴 본문을 끝까지 보존합니다. '*600
    response = client.patch(base+f"/regions/{region['id']}", json={'source': source, 'translation': translated})
    assert response.status_code == 200
    saved = response.json()['regions'][0]
    assert saved['source'] == source and saved['translation'] == translated


def test_runtime_reports_loaded_server_version(client, monkeypatch):
    monkeypatch.setattr(server.translation, 'available_models', lambda: {'connected': True, 'models': [], 'preferred': ''})
    response = client.get('/api/status')
    assert response.status_code == 200
    assert response.json()['version'] == server.app.version


def test_source_correction_does_not_silently_reuse_old_translation(client):
    page = create_page(client)
    base = f"/api/sessions/{page['id']}"
    r = client.post(base+'/regions', json={'bbox': [20, 20, 200, 250]}).json()['regions'][0]
    endpoint = base+f"/regions/{r['id']}?render=true"
    initial = {'source': '七時です。', 'translation': '일곱 시입니다.'}
    assert client.patch(endpoint, json=initial).status_code == 200
    # The editor submits unchanged Korean along with the corrected Japanese.
    corrected = client.patch(endpoint, json={**initial, 'source': '九時です。'}).json()['regions'][0]
    assert corrected['translation_stale'] and corrected['translation'] == initial['translation']
    reader = client.get(f"/api/reader/{page['id']}").json()['regions'][0]
    assert reader['translation_stale']
    confirmed = client.patch(endpoint, json={'confirm_translation': True}).json()['regions'][0]
    assert not confirmed['translation_stale']
    assert confirmed['translated_source'] == '九時です。'
    assert confirmed['translation_origin'] == 'manual'


def test_layout_buttons_render_existing_korean_without_translation_or_color_changes(client, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Layout changes must not invoke Ollama or OCR')
    monkeypatch.setattr(server.translation, 'translate', forbidden)
    monkeypatch.setattr(server.models, 'ocr', forbidden)
    page = create_page(client)
    base = f"/api/sessions/{page['id']}"
    first = client.post(base+'/regions', json={'bbox': [20, 20, 110, 300]}).json()['regions'][0]
    created = client.post(base+'/regions', json={'bbox': [130, 20, 220, 300]}).json()
    second = next(r for r in created['regions'] if r['id'] == created['selected_id'])
    text = '가나다라마바사'
    for region in (first, second):
        assert client.patch(base+f"/regions/{region['id']}", json={
            'translation': text, 'text_fill': 'solid', 'color_start': '#123456', 'max_font': 24}).status_code == 200
    vertical = client.post(base+'/layout', json={'writing_mode': 'vertical'}).json()
    assert all(r['writing_mode'] == 'vertical' and r['translation'] == text for r in vertical['regions'])
    before = np.array(Image.open(storage.output_path(storage.load(page['id']))))
    horizontal = client.post(base+'/layout', json={'writing_mode': 'horizontal', 'region_ids': [first['id']]}).json()
    by_id = {r['id']: r for r in horizontal['regions']}
    assert by_id[first['id']]['writing_mode'] == 'horizontal'
    assert by_id[second['id']]['writing_mode'] == 'vertical'
    assert all(r['color_start'] == '#123456' and r['translation'] == text for r in horizontal['regions'])
    after = np.array(Image.open(storage.output_path(storage.load(page['id']))))
    assert not np.array_equal(before[:, :120], after[:, :120])
    assert np.array_equal(before[:, 120:], after[:, 120:])
    restored = client.post(base+'/undo').json()
    assert all(r['writing_mode'] == 'vertical' for r in restored['regions'])
    assert client.post(base+'/layout', json={'writing_mode': 'bogus'}).status_code == 422
    assert client.post(base+'/layout', json={'writing_mode': 'vertical', 'region_ids': ['missing']}).status_code == 404


def test_default_output_direction_applies_to_new_manual_regions(client):
    page = create_page(client)
    base = f"/api/sessions/{page['id']}"
    assert client.post(base+'/layout', json={'writing_mode': 'horizontal'}).status_code == 200
    result = client.post(base+'/regions', json={'bbox': [20, 20, 210, 300]}).json()
    assert result['regions'][0]['writing_mode'] == 'horizontal'
    result = client.post(base+'/regions', json={'bbox': [40, 40, 190, 280], 'writing_mode': 'vertical'}).json()
    selected = next(r for r in result['regions'] if r['id'] == result['selected_id'])
    assert selected['writing_mode'] == 'vertical'


def test_edit_render_download_and_export(client):
    state = create_page(client)
    base = f"/api/sessions/{state['id']}"
    response = client.post(f'{base}/regions', json={'bbox': [30, 40, 210, 280]})
    assert response.status_code == 200
    region = response.json()['regions'][0]
    response = client.patch(f"{base}/regions/{region['id']}", json={'source': 'こんにちは', 'translation': '안녕하세요'})
    assert response.status_code == 200
    assert client.get(base + '/download').status_code == 409
    state = storage.load(state['id'])
    storage.render(state)
    response = client.get(base + '/download')
    assert response.status_code == 200
    assert response.headers['content-type'] == 'image/png'
    rendered = np.array(Image.open(io.BytesIO(response.content)))
    assert np.array_equal(rendered[:40], np.full_like(rendered[:40], 255))
    exported = client.get(base + '/export')
    with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
        project = json.loads(archive.read('project.json'))
        assert project['regions'][0]['translation'] == '안녕하세요'
        assert 'original.png' in archive.namelist()
        assert 'translated.png' in archive.namelist()
    assert client.get('/api/sessions').json()[0]['id'] == state['id']


def test_bad_upload_coordinates_and_paths_are_rejected(client):
    assert client.post('/api/upload', files={'file': ('bad.txt', b'not a png')}).status_code == 400
    state = create_page(client)
    base = f"/api/sessions/{state['id']}"
    assert client.post(base + '/regions', json={'bbox': [2, 2, 3, 3]}).status_code == 400
    assert client.get('/api/sessions/not-a-uuid').status_code == 404
    assert client.get(f"/files/{state['id']}/project.json").status_code == 404
    assert client.get(base + '/download').status_code == 409


def test_manual_mask_cannot_paint_outside_its_box(client):
    state = create_page(client)
    base = f"/api/sessions/{state['id']}"
    region = client.post(base + '/regions', json={'bbox': [30, 40, 210, 280]}).json()['regions'][0]
    response = client.post(f"{base}/regions/{region['id']}/mask", json={
        'kind': 'ink', 'radius': 40, 'points': [[30, 40], [210, 280]]})
    assert response.status_code == 200
    region = response.json()['regions'][0]
    from manga_translator.geometry import safe_mask
    raw = storage.load(state['id'])
    ink = storage.mask(raw, region, 'ink')
    bubble = storage.mask(raw, region)
    assert not np.any(ink[safe_mask(bubble, region['margin']) == 0])
    assert np.count_nonzero(ink)
    response = client.post(f"{base}/regions/{region['id']}/undo-mask")
    assert response.status_code == 200
    assert not np.any(storage.mask(storage.load(state['id']), region, 'ink'))
    assert client.post(f"{base}/regions/{region['id']}/undo-mask").status_code == 409
