from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from manga_translator import models, storage, pipeline
from manga_translator.ppocr_v6 import prepare, decode, horizontalize
from scripts.overlap_fixture import fixture_font


def test_ctc_collapses_time_repeats_but_keeps_repeated_characters_after_blank():
    values = np.eye(4, dtype=np.float32)[[1, 1, 0, 1, 2, 2, 0, 3]][None]
    assert decode(values, ['blank', 'あ', 'い', ' ']) == 'ああい '
    with pytest.raises(RuntimeError):
        decode(values, ['wrong'])


def test_official_bgr_normalization_and_padding_preserve_aspect_ratio():
    image = Image.new('RGB', (40, 40), (255, 0, 0))
    tensor = prepare(image)
    assert tensor.shape == (1, 3, 48, 320) and tensor.dtype == np.float32
    assert np.all(tensor[0, 0, :, :48] == -1) and np.all(tensor[0, 2, :, :48] == 1)
    assert np.all(tensor[:, :, :, 48:] == 0)
    assert prepare(Image.new('RGB', (4000, 48))).shape == (1, 3, 48, 3200)


def test_vertical_reflow_keeps_all_glyph_pixels_once_and_does_not_rotate_them():
    image = Image.new('RGB', (46, 260), 'white')
    draw = ImageDraw.Draw(image)
    for row, char in enumerate('茨の道は選ん'):
        draw.text((3, row*41), char, font=fixture_font(32), fill='black')
    strip = horizontalize(image)
    assert strip.width > strip.height
    assert np.count_nonzero(np.array(image.convert('L')) < 180) == np.count_nonzero(np.array(strip.convert('L')) < 180)


def test_group_ocr_selects_engine_preserves_order_and_checks_cancel(monkeypatch):
    calls = []
    monkeypatch.setattr(models, 'ocr', lambda image, engine='manga_ocr': calls.append((image.width, engine)) or str(image.width))
    checks = []
    token = SimpleNamespace(check=lambda: checks.append(True))
    groups = [[Image.new('RGB', (10, 10)), Image.new('RGB', (20, 10))], [Image.new('RGB', (30, 10))]]
    assert models.read_ocr_groups(groups, 'ppocr_v6', cancel_token=token) == '1020\n30'
    assert calls == [(10, 'ppocr_v6'), (20, 'ppocr_v6'), (30, 'ppocr_v6')] and len(checks) == 3
    with pytest.raises(ValueError):
        models.read_ocr_groups([], 'invalid')


def test_pipeline_ocr_uses_selected_engine_and_marks_old_translation_stale(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image = Image.new('RGB', (200, 180), 'white')
    ImageDraw.Draw(image).text((20, 30), '元の文字', font=fixture_font(26), fill='black')
    state = storage.create(image, 'ocr.png')
    region = storage.add_region(state, [5, 5, 195, 175], np.full((170, 190), 255, np.uint8), text_direction='horizontal')
    region['source'] = 'old'
    storage.bind_translation(region, '저장된 번역')
    storage.save(state)
    seen = []
    monkeypatch.setattr(models, 'ocr', lambda crop, engine='manga_ocr': seen.append(engine) or '新しい原文')
    request = SimpleNamespace(action='ocr', ocr_engine='ppocr_v6', region_ids=None, exclude_effects=False)
    result = pipeline.process_page(state['id'], request, lambda *args: None)
    assert seen == ['ppocr_v6']
    assert result['regions'][0]['ocr_engine'] == 'ppocr_v6'
    assert result['regions'][0]['translation'] == '저장된 번역'
    assert storage.translation_is_stale(result['regions'][0])


def test_api_rejects_unknown_engine_and_defaults_to_v6():
    from app import JobRequest
    from pydantic import ValidationError
    assert JobRequest(action='ocr').ocr_engine == 'ppocr_v6_gpu'
    assert JobRequest(action='full', ocr_engine='manga_ocr').ocr_engine == 'manga_ocr'
    with pytest.raises(ValidationError):
        JobRequest(action='ocr', ocr_engine='invalid')


def test_v6_keeps_horizontal_line_context_instead_of_manga_square_chunks(monkeypatch):
    image = Image.new('RGB', (850, 70), 'white')
    ImageDraw.Draw(image).text((8, 8), '明日の朝は駅で待っています。', font=fixture_font(36), fill='black')
    monkeypatch.setattr(storage, 'ocr_crop', lambda *args: image)
    region = {'text_direction': 'horizontal'}
    assert len(storage.ocr_crop_groups({}, region, 'ppocr_v6')[0]) == 1
    assert len(storage.ocr_crop_groups({}, region, 'manga_ocr')[0]) > 1


def test_gpu_batchnorm_fusion_preserves_eval_output():
    import torch
    from manga_translator.ppocr_gpu import fuse_inference_batchnorm
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.convolution = torch.nn.Conv2d(3, 4, 3, padding=1, bias=False)
            self.normalization = torch.nn.BatchNorm2d(4)
        def forward(self, x):
            return self.normalization(self.convolution(x))
    block = Block().eval()
    block.normalization.running_mean.fill_(.3)
    block.normalization.running_var.fill_(1.7)
    inputs = torch.randn(1, 3, 8, 8)
    with torch.inference_mode():
        expected = block(inputs)
        actual = fuse_inference_batchnorm(block)(inputs)
    assert isinstance(block.normalization, torch.nn.Identity)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_empty_ocr_removes_failed_region_and_undo_keeps_existing_text(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    state = storage.create(Image.new('RGB', (100, 100), 'white'), 'empty.png')
    region = storage.add_region(state, [5, 5, 95, 95], np.full((90, 90), 255, np.uint8))
    region.update(source='既存の原文', translation='보관할 번역')
    storage.save(state)
    monkeypatch.setattr(storage, 'ocr_crop_groups', lambda *args: [[Image.new('RGB', (20, 20))]])
    monkeypatch.setattr(models, 'ocr', lambda *args, **kwargs: '')
    request = SimpleNamespace(action='ocr', ocr_engine='ppocr_v6', region_ids=None, exclude_effects=False)
    result=pipeline.process_page(state['id'], request, lambda *args: None)
    assert result['regions']==[]
    assert result['ocr_report']['removed'][0]['id']==region['id']
    restored,_=storage.undo_edit(result)
    saved = restored['regions'][0]
    assert saved['source'] == '既存の原文' and saved['translation'] == '보관할 번역'


def test_two_short_kana_keep_their_own_strokes_when_reflowed():
    image = Image.new('RGB', (26, 40), 'white')
    draw = ImageDraw.Draw(image)
    for row in range(2):
        draw.text((5, row*14), 'こ', font=fixture_font(14), fill='black')
    pixels = np.array(image.convert('L')) < 180
    _, xs = np.nonzero(pixels)
    glyph_width = int(xs.max()-xs.min()+1)
    strip = horizontalize(image)
    assert strip.width == (glyph_width+6)*2
    assert np.count_nonzero(np.array(strip.convert('L')) < 180) == np.count_nonzero(pixels)


def test_balloon_corner_specks_do_not_widen_the_vertical_ocr_columns(tmp_path, monkeypatch):
    from scripts.audit_ocr import tight_fixture
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    state = storage.create(tight_fixture(), 'tight.png')
    region = storage.add_region(state, [85, 10, 195, 370], np.full((360, 110), 255, np.uint8), text_direction='vertical')
    groups = storage.ocr_crop_groups(state, region, 'ppocr_v6')
    assert len(groups) == 1 and len(groups[0]) == 2
    assert max(crop.width for crop in groups[0]) < 36


def test_small_kana_keep_a_full_width_cell_instead_of_becoming_large_kana():
    image = Image.new('RGB', (45, 100), 'white')
    draw = ImageDraw.Draw(image)
    for row, char in enumerate('大っ字'):
        draw.text((6, row*30), char, font=fixture_font(22), fill='black')
    strip = horizontalize(image)
    assert strip.width == strip.height*3
    assert np.count_nonzero(np.array(strip.convert('L')) < 180) == np.count_nonzero(np.array(image.convert('L')) < 180)
