import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.overlap_fixture import vertical_paragraph
from manga_translator import storage
from manga_translator.enclosed_text import recover_enclosed_anchors
from manga_translator.text_regions import group_lines, reconcile_balloons


@pytest.mark.parametrize('negative', [False, True])
@pytest.mark.parametrize('separate', [False, True])
def test_closed_paragraph_recovers_all_columns_without_duplicate_or_missing_ink(tmp_path, monkeypatch, negative, separate):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image, boxes = vertical_paragraph(negative)
    rgb = np.array(image)
    # Mimic the actual model: incomplete tails and three columns below the
    # unanchored confidence threshold. A split must not throw these away.
    lines = [{'bbox': [x-8, y, r+8, b-60], 'confidence': score}
             for (x, y, r, b), score in zip(boxes, [.71, .89, .74, .87, .74])]
    anchors = recover_enclosed_anchors(rgb, lines, [])
    assert len(anchors) == 1 and anchors[0]['confidence'] == 0
    blocks = group_lines(lines, rgb, anchors, separate)
    regions = reconcile_balloons(anchors, blocks, rgb)
    assert len(regions) == (5 if separate else 1)
    state = storage.create(image, 'closed.png')
    coverage = np.zeros(rgb.shape[:2], np.int16)
    truth = np.zeros(rgb.shape[:2], bool)
    for x, y, r, b in boxes:
        truth[y:b, x:r] = rgb[y:b, x:r, 0] > 128 if negative else rgb[y:b, x:r, 0] < 128
    for candidate in regions:
        region = storage.add_region(state, **candidate)
        x, y, r, b = region['bbox']
        coverage[y:b, x:r] += (storage.mask(state, region, 'ink') > 0).astype(np.int16)
    assert np.count_nonzero(truth) > 1000
    assert not np.any(coverage[truth] == 0)
    assert not np.any(coverage[truth] > 1)


def test_closed_blank_box_and_artwork_do_not_become_text_anchors():
    image = Image.new('RGB', (300, 400), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 290, 390), outline='black', width=3)
    lines = [{'bbox': [30, 30, 50, 200], 'confidence': .9}]
    assert not recover_enclosed_anchors(np.array(image), lines, [])
    draw.ellipse((40, 50, 260, 350), fill='black')
    assert not recover_enclosed_anchors(np.array(image), lines, [])


def test_closed_text_without_learned_support_is_not_promoted_blindly():
    image, _ = vertical_paragraph()
    assert not recover_enclosed_anchors(np.array(image), [], [])


@pytest.mark.parametrize('negative', [False, True])
def test_japanese_fixture_uses_real_glyphs_and_monochrome_ink_stays_solid(tmp_path, monkeypatch, negative):
    from scripts.overlap_fixture import fixture_font
    from manga_translator.original_colors import source_colors
    font = fixture_font(22)
    assert bytes(font.getmask('楽')) != bytes(font.getmask('\uffff'))
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image, boxes = vertical_paragraph(negative)
    rgb = np.array(image)
    anchors = recover_enclosed_anchors(rgb, [{'bbox': box, 'confidence': .9} for box in boxes], [])
    state = storage.create(image, 'solid.png')
    region = storage.add_region(state, **anchors[0])
    x, y, r, b = region['bbox']
    style = source_colors(rgb[y:b, x:r], storage.mask(state, region), storage.mask(state, region, 'ink'))
    assert style['mode'] == 'solid'
    assert np.max(np.abs(style['color']-(255 if negative else 0))) < 16
