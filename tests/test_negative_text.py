import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_translator.config import font_path
from manga_translator.negative_text import detect_negative_text, merge_negative_candidates


def narration_image(with_text=True):
    image = Image.new('RGB', (260, 360), 'white')
    draw = ImageDraw.Draw(image)
    draw.polygon([(10, 80), (50, 110), (30, 10), (90, 45), (120, 0),
                  (170, 55), (230, 5), (215, 90), (259, 110), (225, 180),
                  (259, 280), (205, 265), (230, 355), (145, 320), (90, 359),
                  (65, 285), (5, 315), (45, 220), (0, 180)], fill='black')
    draw.rectangle((48, 45, 210, 310), fill='black')
    if with_text:
        font = ImageFont.truetype(font_path(), 24)
        for x in (72, 106, 140):
            for i, char in enumerate('ABCDEF'):
                draw.text((x, 65+i*34), char, fill='white', font=font)
    return np.array(image)


def test_dark_narration_text_can_be_found_without_model_bubbles():
    image = narration_image()
    candidates = detect_negative_text(image)
    assert candidates
    assert all(item['detection_source'] == 'negative_text' for item in candidates)
    # At least one block must span multiple lines instead of detecting a single
    # ray of the starburst as a speech balloon.
    assert any(item['bbox'][3]-item['bbox'][1] > 120 for item in candidates)


def test_black_burst_without_text_is_not_an_ocr_region():
    assert not detect_negative_text(narration_image(with_text=False))


def test_complete_text_block_replaces_a_model_partial_selection():
    partial = {'bbox': [20, 20, 40, 80], 'bubble': np.full((60, 20), 255, np.uint8)}
    complete = {'bbox': [10, 10, 90, 90], 'bubble': np.full((80, 80), 255, np.uint8),
                'detection_source': 'negative_text'}
    assert merge_negative_candidates([partial], [complete]) == [complete]
