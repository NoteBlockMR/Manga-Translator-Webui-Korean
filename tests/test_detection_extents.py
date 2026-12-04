from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
from manga_translator import models
from manga_translator import storage
from manga_translator.dark_text import detect_dark_text
from manga_translator.text_regions import group_lines
from scripts.overlap_fixture import fixture_font
from scripts.audit_region_shapes import fixtures
from manga_translator.text_evidence import has_text_layout, repeated_outline_boxes
from manga_translator.color_text import combine_color_regions
from manga_translator.effects import is_excluded


def test_high_confidence_detector_box_with_no_ink_is_rejected(monkeypatch):
    monkeypatch.setattr(models, 'device', lambda: 'cpu')
    monkeypatch.setattr(models, 'detector', lambda: SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(masks=None)]))
    box = SimpleNamespace(xyxy=np.array([[30, 20, 120, 200]]), conf=np.array(.99))
    monkeypatch.setattr(models, '_text_detector', SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=[box])]))
    assert models.detect(Image.new('RGB', (180, 260), 'white'), detailed=False) == []


def test_long_sparse_column_is_not_suppressed_by_a_partial_model_box():
    image = next(image for name, image, text in fixtures() if name == 'portrait')
    blocks = group_lines([{'bbox': [86, 35, 118, 600], 'confidence': .4}], np.array(image))
    assert len(blocks) == 2
    assert any(block['bbox'][3] >= 820 for block in blocks)
    assert any(block['bbox'][3] >= 680 and block['bbox'][0] < 100 for block in blocks)


def test_wide_rows_with_large_line_spacing_are_not_lost():
    image = next(image for name, image, text in fixtures() if name == 'landscape')
    rows = detect_dark_text(np.array(image))
    assert sum(len(row['color_text_lines']) for row in rows) == 3
    truth = np.array(image)[:, :, 0] < 120
    covered = np.zeros(truth.shape, bool)
    for region in rows:
        x, y, r, b = region['bbox']
        covered[y:b, x:r] = True
    assert not np.any(truth & ~covered)


def test_repeated_window_frames_are_not_promoted_as_dark_caption_rows():
    image = Image.new('RGB', (921, 246), 'white')
    draw = ImageDraw.Draw(image)
    for row in range(4):
        for col in range(20):
            x, y = 15+col*43, 15+row*55
            draw.rectangle((x, y, x+25, y+30), outline='black', width=2)
    assert detect_dark_text(np.array(image)) == []


def test_geometric_windows_are_rejected_but_repeated_real_kanji_are_kept():
    image = next(image for name, image, text in fixtures() if name == 'empty_window_frames')
    assert repeated_outline_boxes(np.array(image)[:, :, 0] < 180)
    assert not has_text_layout(np.array(image), np.full((246, 921), 255, np.uint8), .99)
    text = Image.new('RGB', (70, 240), 'white')
    draw = ImageDraw.Draw(text)
    for row, char in enumerate('口口口口口'):
        draw.text((20, 10+row*40), char, font=fixture_font(28), fill='black')
    assert not repeated_outline_boxes(np.array(text)[:, :, 0] < 180)
    assert has_text_layout(np.array(text), np.full((240, 70), 255, np.uint8), .95)


def test_wide_white_caption_recovers_every_row_and_retains_polarity():
    image = next(image for name, image, text in fixtures() if name == 'negative_landscape')
    regions = detect_dark_text(np.array(image), light=True)
    assert sum(len(r['color_text_lines']) for r in regions) == 3
    assert all(r['ink_mode'] == 'light_on_dark' and r['text_color_hint'] == [235, 235, 235] for r in regions)


def test_horizontal_fallback_does_not_rejoin_already_detected_vertical_columns():
    from scripts.overlap_fixture import vertical_paragraph
    image, boxes = vertical_paragraph()
    rgb = np.array(image)
    existing = []
    for x, y, r, b in boxes:
        existing.append({'bbox': [x-3, y-3, r+3, b+3], 'text_bbox': [x, y, r, b], 'text_direction': 'vertical',
                         'bubble': np.full((b-y+6, r-x+6), 255, np.uint8)})
    fallback = detect_dark_text(rgb)
    combined = combine_color_regions(existing, fallback, rgb)
    assert len(combined) == 5 and all(r['text_direction'] == 'vertical' for r in combined)


def test_confirmed_empty_legacy_records_are_cleaned_with_undo_but_edits_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    state = storage.create(Image.new('RGB', (240, 240), 'white'), 'empty.png')
    regions = [storage.add_region(state, [10, 10, 210, 210], np.full((200, 200), 255, np.uint8)) for _ in range(4)]
    regions[1]['manual'] = True
    regions[2]['locked'] = True
    regions[3]['translation'] = '보관할 편집'
    storage.save(state)
    assert storage.prune_empty_auto_regions(state) == [regions[0]['id']]
    assert len(state['regions']) == 3
    restored = storage.undo_edit(state)
    assert len(restored[0]['regions']) == 4
