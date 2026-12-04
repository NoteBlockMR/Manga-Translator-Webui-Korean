import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from manga_translator.rendering import compose_region, center_text_layer, vertical_lines


@pytest.mark.parametrize('mode', ['horizontal', 'vertical', 'vertical_rl'])
def test_visible_glyphs_are_centered_in_the_balloon_body(mode):
    mask = Image.new('L', (320, 400), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((50, 20, 290, 360), fill=255)
    draw.polygon([(50, 270), (0, 390), (120, 315)], fill=255)
    bubble = np.array(mask)
    image = np.full((400, 320, 3), 255, np.uint8)
    output, warning = compose_region(image, bubble, np.zeros_like(bubble), '여기에도 살고 있네.', max_font=28,
                                     writing_mode=mode, text_fill='solid', color_start='#000000')
    yy, xx = np.nonzero(np.any(output != image, axis=2))
    assert len(xx) and abs((int(xx.min())+int(xx.max()))/2-170) < 12
    assert not np.any(np.any(output != image, axis=2) & (bubble == 0))


def test_centering_moves_the_visible_bounds_not_font_advance_and_keeps_all_pixels():
    safe = np.zeros((140, 240), np.uint8)
    safe[10:130, 30:210] = 255
    layer = Image.new('RGBA', (240, 140))
    ImageDraw.Draw(layer).rectangle((35, 15, 74, 34), fill='black')
    result = center_text_layer(layer, safe)
    assert result.getbbox() == (100, 60, 140, 80)
    assert np.count_nonzero(np.array(result)[:, :, 3]) == 800


def test_vertical_columns_are_balanced_instead_of_leaving_one_long_left_column():
    text = '여기에도 생명체가 많이 살고 있네.'
    columns = vertical_lines(text, 18)
    assert len(columns) == 2 and max(map(len, columns))-min(map(len, columns)) <= 1
    assert ''.join(columns) == text.replace(' ', '\u3000')


def test_explicit_vertical_paragraphs_and_every_character_are_preserved():
    columns = vertical_lines('첫 번째 문단\n둘째 문단', 4)
    assert ''.join(columns) == '첫\u3000번째\u3000문단둘째\u3000문단'
    assert all(len(column) <= 4 for column in columns)
