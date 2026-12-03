import numpy as np
from PIL import Image, ImageDraw

from manga_translator.ocr_layout import horizontal_paragraph, vertical_paragraph, split_line
from scripts.overlap_fixture import fixture_font


def test_dense_horizontal_paragraph_keeps_every_ink_pixel_once():
    image = Image.new('RGB', (720, 400), 'white')
    draw = ImageDraw.Draw(image)
    lines = ['青い空を見上げて歩きます。', '明日の朝は駅で待っています。', '山の向こうに小さな村があります。']
    for row, text in enumerate(lines*3):
        draw.text((8, row*40), text, font=fixture_font(32), fill='black')
    crops = horizontal_paragraph(image)
    original = np.count_nonzero(np.array(image.convert('L')) < 180)
    assert len(crops) >= 9
    assert sum(np.count_nonzero(np.array(c.convert('L')) < 180) for c in crops) == original


def test_long_line_splits_only_in_whitespace_and_retains_last_character():
    image = Image.new('RGB', (1400, 50), 'white')
    ImageDraw.Draw(image).text((5, 2), '最後の文字まで読み取ります。'*3, font=fixture_font(30), fill='black')
    pieces = split_line(image)
    assert len(pieces) > 2
    assert sum(np.count_nonzero(np.array(c.convert('L')) < 180) for c in pieces) == np.count_nonzero(np.array(image.convert('L')) < 180)


def test_tightly_typeset_vertical_columns_are_not_fused_before_ocr():
    image = Image.new('RGB', (80, 340), 'white')
    draw = ImageDraw.Draw(image)
    for x, text in [(45, 'ここにも沢山生命体が'), (21, '住んでるみたいだね')]:
        for row, char in enumerate(text):
            draw.text((x, 8+row*28), char, font=fixture_font(22), fill='black')
    columns = vertical_paragraph(image)
    assert len(columns) == 2
    assert sum(np.count_nonzero(np.array(c.convert('L')) < 180) for c in columns) == np.count_nonzero(np.array(image.convert('L')) < 180)
