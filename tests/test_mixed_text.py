from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_translator import models, storage
from manga_translator.color_text import combine_color_regions, detect_color_text
from manga_translator.config import font_path
from manga_translator.dark_text import detect_dark_text
from manga_translator.text_regions import deduplicate_regions
from scripts.overlap_fixture import fixture_font


def mixed_caption():
    image = Image.new('RGB', (1000, 850), '#b9cfdb')
    draw = ImageDraw.Draw(image)
    font = fixture_font(24)
    for x, y, color, rows in [(450, 20, '#d62661', 3), (450, 150, '#111111', 5),
                              (450, 360, '#d62661', 3), (450, 500, '#111111', 4),
                              (20, 650, '#111111', 5)]:
        for row in range(rows):
            draw.text((x, y+row*34), '今日はよい天気です。みんなで町を歩こう。',
                      font=font, fill=color, stroke_width=2, stroke_fill='white')
    return image


def test_mixed_caption_keeps_all_three_black_and_both_pink_paragraphs():
    rgb = np.array(mixed_caption())
    dark = detect_dark_text(rgb)
    colored = detect_color_text(rgb)
    assert len(dark) == 3
    assert sorted(len(r['color_text_lines']) for r in dark) == [4, 5, 5]
    assert len(colored) == 2
    combined = deduplicate_regions(combine_color_regions(dark, colored))
    assert len(combined) == 5


def test_real_detector_fallback_keeps_dark_text_when_learned_model_returns_no_boxes(monkeypatch):
    monkeypatch.setattr(models, 'device', lambda: 'cpu')
    monkeypatch.setattr(models, 'detector', lambda: SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(masks=None)]))
    monkeypatch.setattr(models, '_text_detector', SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=[])]))
    result = models.detect(mixed_caption())
    assert len(result) == 5
    assert sum(item['detection_source'] == 'dark_text' for item in result) == 3


def test_dark_fallback_produces_nonempty_ocr_inputs_without_pink_glyphs(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image = mixed_caption()
    state = storage.create(image, 'mixed.png')
    regions = detect_dark_text(np.array(image))
    for item in regions:
        region = storage.add_region(state, **item)
        groups = storage.ocr_crop_groups(state, region)
        assert len(groups) == len(item['color_text_lines'])
        for group in groups:
            assert group
            assert all(np.any(np.array(crop) == 0) for crop in group)
            assert all(set(np.unique(np.array(crop))) == {0, 255} for crop in group)


def test_different_inks_are_not_removed_by_coordinate_deduplication():
    black = {'bbox': [10, 10, 400, 100], 'text_bbox': [10, 10, 400, 100], 'text_color_hint': [20, 20, 20]}
    pink = {**black, 'text_color_hint': [214, 38, 97]}
    assert len(combine_color_regions([black], [pink])) == 2
    assert len(deduplicate_regions([black, pink])) == 2
    assert len(deduplicate_regions([black, dict(black)])) == 1


def test_dark_artwork_and_a_single_text_row_do_not_create_paragraphs():
    image = Image.new('RGB', (600, 400), 'white')
    draw = ImageDraw.Draw(image)
    for x in range(20, 550, 60):
        draw.rectangle((x, 20, x+25, 50), fill='black')
        draw.line((x, 70, x+100, 250), fill='black', width=2)
    draw.text((20, 320), '今日はよい天気です。', font=ImageFont.truetype(font_path(), 24), fill='black')
    assert not detect_dark_text(np.array(image))
