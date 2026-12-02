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
