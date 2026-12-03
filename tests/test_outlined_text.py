import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_translator import storage
from manga_translator.config import font_path
from manga_translator.outlined_text import detect_outlined_vertical


def caption(xs=(18,)):
    image = Image.new('RGB', (160, 570), '#5360af')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path(), 22)
    for x in xs:
        for row, char in enumerate('街も大陸も私の言葉で楽しくなるね'):
            draw.text((x, 8+row*30), char, font=font, fill='white', stroke_width=3, stroke_fill='black')
    return image


def test_overlapping_low_confidence_fragments_recover_one_outlined_column():
    image = caption()
    regions = detect_outlined_vertical(np.array(image), [
        {'bbox': [14, 5, 44, 290], 'confidence': .58},
        {'bbox': [14, 240, 44, 560], 'confidence': .34},
    ])
    assert len(regions) == 1
    assert regions[0]['text_direction'] == 'vertical'
    assert regions[0]['text_bbox'][3] > 480


def test_parallel_outlined_columns_stay_separate_and_artwork_is_rejected():
    rgb = np.array(caption((18, 108)))
    lines = [{'bbox': [x, 5, x+30, 560], 'confidence': .58} for x in (14, 104)]
    assert len(detect_outlined_vertical(rgb, lines)) == 2
    draw = Image.new('RGB', (80, 570), 'black')
    ImageDraw.Draw(draw).rectangle((20, 20, 40, 550), fill='white')
    assert not detect_outlined_vertical(np.array(draw), [{'bbox': [14, 5, 50, 560], 'confidence': .58}])
    assert not detect_outlined_vertical(rgb, [])


def test_outlined_ocr_removes_background_and_chunks_without_cutting_glyphs(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image = caption()
    region = detect_outlined_vertical(np.array(image), [{'bbox': [14, 5, 44, 560], 'confidence': .58}])[0]
    state = storage.create(image, 'caption.png')
    region = storage.add_region(state, **region)
    whole = np.array(storage.ocr_crop(state, region))
    groups = storage.ocr_crop_groups(state, region)
    assert len(groups) == 1 and len(groups[0]) >= 2
    assert set(np.unique(whole)) == {0, 255}
    assert sum(np.count_nonzero(np.array(crop) == 0) for crop in groups[0]) == np.count_nonzero(whole == 0)
    for crop in groups[0][:-1]:
        assert np.all(np.array(crop)[-1] == 255)
