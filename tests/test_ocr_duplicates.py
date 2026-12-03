from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from manga_translator import models, pipeline, storage
from manga_translator.config import font_path
from manga_translator.color_text import combine_color_regions
from manga_translator.text_regions import deduplicate_regions, group_lines, merge_overlapping_lines


def region(box, **kwargs):
    x, y, r, b = box
    return dict(bbox=box, text_bbox=box, bubble=np.full((b-y, r-x), 255, np.uint8), **kwargs)


@pytest.mark.parametrize('separate', [False, True])
def test_overlapping_fragments_of_one_column_are_read_as_one_region(separate):
    rgb = np.full((240, 100, 3), 255, np.uint8)
    lines = [{'bbox': [20, 20, 40, 140], 'confidence': .95},
             {'bbox': [20, 80, 40, 200], 'confidence': .93}]
    result = group_lines(lines, rgb, separate_vertical_lines=separate)
    assert len(result) == 1
    assert result[0]['bbox'] == [20, 20, 40, 200]
    assert lines[0]['bbox'] == [20, 20, 40, 140]


def test_partial_fallback_does_not_duplicate_or_truncate_complete_caption():
    complete = region([20, 20, 40, 200], detection_source='text_model')
    partial = region([20, 80, 40, 200], detection_source='outlined_text')
    assert combine_color_regions([complete], [partial]) == [complete]
    # A complete normalized fallback may replace a partial learned detection.
    assert combine_color_regions([partial], [complete]) == [complete]


def test_coordinate_dedup_keeps_distinct_lines_even_when_their_words_are_identical():
    one = region([20, 20, 40, 200], source='同じ言葉')
    duplicate = region([21, 21, 41, 199], source='同じ言葉')
    right = region([45, 20, 65, 200], source='同じ言葉')
    below = region([20, 210, 40, 390], source='同じ言葉')
    kept = deduplicate_regions([one, duplicate, right, below])
    assert len(kept) == 3
    assert kept[0] is one and kept[1] is right and kept[2] is below


def test_overlap_chain_is_merged_without_joining_parallel_columns():
    lines = [{'bbox': box, 'confidence': .95} for box in (
        [20, 20, 40, 120], [20, 160, 40, 260], [20, 90, 40, 190], [45, 20, 65, 260])]
    merged = merge_overlapping_lines(lines)
    assert len(merged) == 2
    assert {tuple(line['bbox']) for line in merged} == {(20, 20, 40, 260), (45, 20, 65, 260)}


@pytest.mark.parametrize('second_box', [[20, 80, 40, 200], [20, 20, 40, 200]])
def test_real_detection_and_pipeline_call_ocr_once_for_overlapping_model_boxes(tmp_path, monkeypatch, second_box):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    monkeypatch.setattr(models, 'device', lambda: 'cpu')
    monkeypatch.setattr(models, 'detector', lambda: SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(masks=None)]))
    boxes = [SimpleNamespace(xyxy=np.array([box]), conf=np.array(.95)) for box in
             ([20, 20, 40, 140], second_box)]
    monkeypatch.setattr(models, '_text_detector', SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=boxes)]))
    image = Image.new('RGB', (100, 240), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path(), 18)
    for i, char in enumerate('あいうえおかき'):
        draw.text((21, 24+i*24), char, font=font, fill='black')
    state = storage.create(image, 'overlapping.png')
    calls = []
    def ocr(crop):
        calls.append(crop.size)
        return '同じ領域は一回'
    monkeypatch.setattr(models, 'ocr', ocr)
    request = SimpleNamespace(action='analyze', confidence=.3, size=1024, detailed=False, region_ids=None)
    result = pipeline.process_page(state['id'], request, lambda *a: None)
    assert len(result['regions']) == 1
    assert result['regions'][0]['text_bbox'] == [20, 20, 40, 200]
    assert len(calls) == 1
    assert result['regions'][0]['source'] == '同じ領域は一回'


def test_color_row_padding_cannot_feed_neighbor_glyphs_to_ocr(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image = Image.new('RGB', (140, 100), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 99, 39), fill='#ff0000')
    draw.rectangle((20, 42, 99, 61), fill='#ff0000')
    state = storage.create(image, 'rows.png')
    item = storage.add_region(state, [10, 10, 120, 80], np.full((70, 110), 255, np.uint8),
                              text_color_hint=[255, 0, 0], color_text_lines=[[20, 20, 100, 40], [20, 42, 100, 62]])
    groups = storage.ocr_crop_groups(state, item)
    assert len(groups) == 2 and all(len(group) == 1 for group in groups)
    assert sum(np.count_nonzero(np.all(np.array(group[0]) == 0, axis=2)) for group in groups) == 80*20*2
    for group in groups:
        pixels = np.array(group[0])
        assert np.all(pixels[:3] == 255) and np.all(pixels[-3:] == 255)


@pytest.mark.parametrize('boxes', [
    [[25, 20, 200, 340], [135, 20, 200, 194], [35, 35, 69, 250]],
    [[53, 1, 216, 355], [28, 20, 208, 348], [135, 20, 208, 194]],
])
def test_nested_column_and_paragraph_boxes_become_one_complete_paragraph(boxes):
    lines = [{'bbox': box, 'confidence': .95} for box in boxes]
    merged = merge_overlapping_lines(lines)
    assert len(merged) == 1
    assert merged[0]['bbox'] == [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                  max(b[2] for b in boxes), max(b[3] for b in boxes)]


def test_final_dedup_removes_nested_columns_even_when_aspect_directions_differ():
    paragraph = region([20, 20, 220, 220])
    column = region([150, 30, 175, 200])
    assert len(deduplicate_regions([paragraph, column])) == 1
