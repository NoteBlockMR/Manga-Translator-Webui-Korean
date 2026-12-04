import numpy as np
from PIL import Image, ImageDraw

from manga_translator import storage
from manga_translator.overlap import merge_detections


def l_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image = Image.new('RGB', (220, 460), 'black')
    draw = ImageDraw.Draw(image)
    polygon = [(70, 5), (200, 5), (200, 255), (120, 255), (120, 450), (10, 450), (10, 220), (70, 220)]
    draw.polygon(polygon, fill='white')
    # Each component is unique or shared; all lie safely inside the L body.
    for x, y in [(150, 20), (100, 40), (100, 90), (100, 140), (100, 190), (75, 285), (35, 340), (75, 395)]:
        draw.rectangle((x, y, x+10, y+13), fill='black')
    state = storage.create(image, 'L.png')
    whole = np.zeros((460, 220), np.uint8)
    import cv2
    cv2.fillPoly(whole, [np.array(polygon, np.int32)], 255)
    specs = []
    for box in ([70, 5, 200, 250], [10, 70, 200, 450]):
        x, y, r, b = box
        specs.append({'bbox': box, 'bubble': whole[y:b, x:r], 'ink_mode': 'dark_on_light', 'text_direction': 'vertical'})
        region = storage.add_region(state, **specs[-1])
        region.update(source='保管する原文', translation='보관할 편집')
    storage.save(state)
    return state, specs, image


def test_partial_overlap_creates_one_union_without_losing_unique_heads_or_tails(tmp_path, monkeypatch):
    state, _, image = l_shape(tmp_path, monkeypatch)
    before = [(r['id'], r['source'], r['translation']) for r in state['regions']]
    storage.refresh_duplicate_flags(state)
    active = [r for r in state['regions'] if not r.get('duplicate_of')]
    assert len(active) == 1 and len(state['regions']) == 3
    union = active[0]
    assert union['merged_from'] == [row[0] for row in before]
    by_id = {r['id']: r for r in state['regions']}
    assert [(by_id[id]['id'], by_id[id]['source'], by_id[id]['translation']) for id, _, _ in before] == before
    x, y, _, _ = union['bbox']
    ink = storage.mask(state, union, 'ink')
    assert ink[25-y, 155-x] and ink[400-y, 80-x]
    assert not storage.output_current(state)
    revision = state['revision']
    storage.refresh_duplicate_flags(state)
    assert len(state['regions']) == 3 and state['revision'] == revision
    assert len(storage.public(state)['regions']) == 3


def test_detection_stage_merges_partial_views_including_both_unique_ends(tmp_path, monkeypatch):
    _, specs, image = l_shape(tmp_path, monkeypatch)
    result = merge_detections(specs, np.array(image))
    assert len(result) == 1 and result[0]['bbox'] == [10, 5, 200, 450]
    assert result[0]['ink_override'][20, 145] > 0
    assert result[0]['ink_override'][395, 70] > 0


def test_hinted_and_model_candidates_union_without_losing_unique_pixels(tmp_path, monkeypatch):
    _, specs, image = l_shape(tmp_path, monkeypatch)
    specs[0]['text_color_hint'] = [20, 20, 20]
    result = merge_detections(specs, np.array(image))
    assert len(result) == 1
    assert result[0]['text_color_hint'] == [20, 20, 20]
    assert result[0]['ink_override'][20, 145] > 0
    assert result[0]['ink_override'][395, 70] > 0


def test_different_colours_do_not_union_even_when_masks_overlap(tmp_path, monkeypatch):
    _, specs, image = l_shape(tmp_path, monkeypatch)
    specs[0]['text_color_hint'] = [255, 50, 100]
    specs[1]['text_color_hint'] = [20, 20, 20]
    assert len(merge_detections(specs, np.array(image))) == 2


def test_unhinted_bridge_cannot_join_distinct_ink_groups():
    from manga_translator.overlap import groups
    regions = [{'bbox': [0, 0, 20, 50], 'text_color_hint': hint} for hint in
               ([20, 20, 20], None, [255, 50, 100])]
    masks = [np.full((50, 20), 255, np.uint8) for _ in regions]
    assert groups(regions, masks) == [[0, 1]]
