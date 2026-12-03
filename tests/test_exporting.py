import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as server
from manga_translator import config, storage


@pytest.fixture
def client(tmp_path, monkeypatch):
    data = tmp_path/'data'
    data.mkdir()
    monkeypatch.setattr(storage, 'DATA', data)
    monkeypatch.setattr(config, 'DATA', data)
    with TestClient(server.app) as client:
        yield client


def ready(filename, relative=None):
    state = storage.create(Image.new('RGB', (40, 50), '#456789'), filename)
    if relative:
        state['source_relative_path'] = relative
    storage.render(state)
    return state


def test_folder_export_preserves_tree_and_existing_files_and_deduplicates_ids(client, tmp_path):
    state = ready('002.jpg', 'chapter/002.jpg')
    destination = tmp_path/'chosen'
    (destination/'chapter').mkdir(parents=True)
    existing = destination/'chapter/002_ko.png'
    existing.write_bytes(b'keep this file')
    response = client.post('/api/batch/export', json={'kind': 'folder', 'path': str(destination), 'session_ids': [state['id'], state['id']]})
    assert response.status_code == 200
    data = response.json()
    assert data['saved'] == 1 and existing.read_bytes() == b'keep this file'
    assert data['files'] == ['chapter/002_ko_2.png']
    assert (destination/data['files'][0]).read_bytes() == storage.output_path(state).read_bytes()
    assert (destination/'_summary.json').is_file()


def test_zip_export_is_ordered_and_overwrite_requires_explicit_native_confirmation(client, tmp_path):
    ten, two = ready('010.jpg'), ready('002.jpg')
    target = tmp_path/'chosen.zip'
    body = {'kind': 'zip', 'path': str(target), 'session_ids': [ten['id'], two['id']]}
    assert client.post('/api/batch/export', json=body).status_code == 200
    with zipfile.ZipFile(target) as archive:
        assert archive.namelist() == ['002_ko.png', '010_ko.png', '_summary.json']
        assert json.loads(archive.read('_summary.json'))['saved'] == 2
    original = target.read_bytes()
    assert client.post('/api/batch/export', json=body).status_code == 400
    assert target.read_bytes() == original
    assert client.post('/api/batch/export', json={**body, 'overwrite': True}).status_code == 200
    assert not list(tmp_path.glob('.manga-export-*'))


def test_stale_translations_are_not_exported_as_completed_pages(client, tmp_path):
    valid, stale = ready('001.jpg'), ready('002.jpg')
    import numpy as np
    region = storage.add_region(stale, [0, 0, 40, 50], np.full((50, 40), 255, np.uint8))
    storage.set_source(region, '七時')
    storage.bind_translation(region, '일곱 시')
    storage.set_source(region, '九時')
    storage.render(stale)
    assert not storage.output_current(stale)
    result = client.post('/api/batch/export', json={'kind': 'folder', 'path': str(tmp_path/'out'), 'session_ids': [valid['id'], stale['id']]}).json()
    assert result['saved'] == 1 and len(result['skipped']) == 1
    assert client.get(f"/api/sessions/{stale['id']}/download").status_code == 409


def test_export_paths_stay_inside_selected_folder(client, tmp_path):
    state = ready('valid.jpg', '../../escape.jpg')
    out = tmp_path/'out'
    response = client.post('/api/batch/export', json={'kind': 'folder', 'path': str(out), 'session_ids': [state['id']]})
    assert response.status_code == 200
    assert response.json()['files'] == ['valid_ko.png']
    assert not (tmp_path/'escape_ko.png').exists()
    assert client.post('/api/batch/export', json={'kind': 'zip', 'path': str(tmp_path/'wrong.jpg'), 'session_ids': [state['id']]}).status_code == 400


def test_save_picker_handles_selection_and_cancel_without_writing(client, monkeypatch, tmp_path):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps({'path': None, 'overwrite': False}))
    monkeypatch.setattr(server.subprocess, 'run', run)
    response = client.post('/api/batch/export/pick', json={'kind': 'zip', 'initial_path': str(tmp_path)})
    assert response.status_code == 200 and response.json()['path'] is None
    assert Path(calls[0][1]).name == 'select_export.py' and calls[0][2] == 'zip'
