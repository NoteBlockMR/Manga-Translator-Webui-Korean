from types import SimpleNamespace

import numpy as np
import pytest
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


def test_tiny_caption_recovers_short_final_lines_without_crossing_paragraphs(tmp_path, monkeypatch):
    from scripts.audit_small_caption import fixture
    image = fixture()
    rgb = np.array(image)
    dark = detect_dark_text(rgb)
    pink = detect_color_text(rgb)
    assert sorted(len(r['color_text_lines']) for r in dark) == [8, 10]
    assert sorted(len(r['color_text_lines']) for r in pink) == [2, 4]
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    state = storage.create(image, 'tiny_caption.png')
    covered = np.zeros(rgb.shape[:2], bool)
    for candidate in combine_color_regions(dark, pink, rgb):
        region = storage.add_region(state, **candidate)
        for x, y, r, b in region['color_text_lines']:
            covered[y:b, x:r] = True
    # Independent foreground colours, not the detector's own seed mask.
    black_pixels = rgb.max(axis=2) < 120
    pink_pixels = (rgb[:, :, 0] > 200) & (rgb[:, :, 0].astype(int)-rgb[:, :, 1] > 50)
    assert not np.any((black_pixels | pink_pixels) & ~covered)


def test_negative_paragraph_background_is_not_a_dark_caption():
    from scripts.overlap_fixture import vertical_paragraph
    rgb = np.array(vertical_paragraph(negative=True)[0])
    assert not detect_dark_text(rgb)


def test_pink_vertical_columns_are_complete_and_stay_separate():
    image = Image.new('RGB', (600, 720), 'white')
    draw = ImageDraw.Draw(image)
    for x, text in [(40, '明日の朝は駅で待っています'), (500, '今日はみんなで町を歩こう')]:
        for row, char in enumerate(text):
            draw.text((x, 25+row*42), char, font=fixture_font(30), fill='#ec60ae')
    rgb = np.array(image)
    regions = combine_color_regions([], detect_color_text(rgb), rgb)
    assert len(regions) == 2
    assert all(r['text_direction'] == 'vertical' for r in regions)
    covered = np.zeros(rgb.shape[:2], bool)
    for region in regions:
        x, y, r, b = region['bbox']
        covered[y:b, x:r] = True
    truth = (rgb[:, :, 0] > 180) & (rgb[:, :, 1] < 180) & (rgb[:, :, 2] > 100)
    assert not np.any(truth & ~covered)


def test_coloured_window_outlines_are_not_vertical_dialogue():
    image = Image.new('RGB', (200, 700), 'white')
    draw = ImageDraw.Draw(image)
    for y in range(30, 650, 70):
        draw.rectangle((70, y, 100, y+35), outline='#ec60ae', width=2)
    assert not detect_color_text(np.array(image))


@pytest.mark.parametrize('color', ['#181818', '#ec60ae'])
def test_stacked_balloons_with_same_column_position_stay_separate(color):
    image = Image.new('RGB', (220, 760), 'white')
    draw = ImageDraw.Draw(image)
    for top in (10, 390):
        draw.ellipse((35, top, 180, top+350), fill='white', outline='black', width=3)
        for row, char in enumerate('明日は町を歩こう'):
            draw.text((90, top+20+row*36), char, font=fixture_font(28), fill=color)
    rgb = np.array(image)
    regions = detect_dark_text(rgb) if color == '#181818' else detect_color_text(rgb)
    regions = combine_color_regions([], regions, rgb)
    assert len(regions) == 2
    assert all(r['text_direction'] == 'vertical' for r in regions)
    assert all(r['bbox'][3] < 380 or r['bbox'][1] > 380 for r in regions)


def test_colour_noise_inside_pink_glyphs_does_not_break_the_column():
    import cv2
    mask = Image.new('L', (220, 1100))
    draw = ImageDraw.Draw(mask)
    for row, char in enumerate('明日の朝はみんなで町を歩こう'):
        draw.text((75, 20+row*65), char, font=fixture_font(48), fill=255)
    rng = np.random.default_rng(17)
    hsv = np.full((1100, 220, 3), [165, 125, 240], np.uint8)
    hsv[:, :, 0] = rng.integers(160, 170, size=mask.size[::-1])
    foreground = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    alpha = np.array(mask)[:, :, None]/255.
    rgb = np.rint(foreground*alpha+255*(1-alpha)).astype(np.uint8)
    regions = combine_color_regions([], detect_color_text(rgb), rgb)
    assert len(regions) == 1 and regions[0]['text_direction'] == 'vertical'
    x, y, r, b = regions[0]['bbox']
    covered = np.zeros(rgb.shape[:2], bool)
    covered[y:b, x:r] = True
    assert not np.any((np.array(mask) > 128) & ~covered)


def test_smooth_coloured_background_is_not_caption_text():
    x = np.linspace(0, 1, 600)[None, :]
    y = np.linspace(0, 1, 400)[:, None]
    rgb = np.empty((400, 600, 3), np.uint8)
    rgb[:, :, 0] = 90+30*x+10*y
    rgb[:, :, 1] = 160+30*x+10*y
    rgb[:, :, 2] = 180+20*x+10*y
    assert not detect_color_text(rgb)


def test_dark_artwork_and_a_single_text_row_do_not_create_paragraphs():
    image = Image.new('RGB', (600, 400), 'white')
    draw = ImageDraw.Draw(image)
    for x in range(20, 550, 60):
        draw.rectangle((x, 20, x+25, 50), fill='black')
        draw.line((x, 70, x+100, 250), fill='black', width=2)
    draw.text((20, 320), '今日はよい天気です。', font=ImageFont.truetype(font_path(), 24), fill='black')
    assert not detect_dark_text(np.array(image))
