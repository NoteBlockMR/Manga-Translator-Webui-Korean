import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.overlap_fixture import fixture_font
from manga_translator.dark_text import detect_dark_text
from manga_translator.color_text import color_seed


@pytest.mark.parametrize('opacity', [1., .35, .2])
@pytest.mark.parametrize('size', [12, 24])
def test_dark_text_on_translucent_panels_is_detected_by_local_contrast(opacity, size):
    width, height = size*24, size*8
    gradient = np.linspace(100, 190, width, dtype=np.uint8)
    rgb = np.empty((height, width, 3), np.uint8)
    rgb[:, :, 0] = gradient
    rgb[:, :, 1] = np.clip(gradient.astype(int)+35, 0, 255)
    rgb[:, :, 2] = gradient
    background = Image.fromarray(rgb)
    panel = Image.new('RGBA', background.size, (255, 255, 255, 140))
    image = Image.alpha_composite(background.convert('RGBA'), panel)
    text = Image.new('RGBA', image.size)
    draw = ImageDraw.Draw(text)
    font = fixture_font(size)
    for row in range(3):
        draw.text((size, size+row*size*2), '画像の文字を読み取ります。', font=font, fill=(0, 0, 0, round(255*opacity)))
    image = Image.alpha_composite(image, text).convert('RGB')
    original = np.array(image)
    regions = detect_dark_text(original)
    assert len(regions) == 1
    assert len(regions[0]['color_text_lines']) == 3
    for x, y, r, b in regions[0]['color_text_lines']:
        assert np.count_nonzero(color_seed(original[y:b, x:r], [20, 20, 20])) > 10
    assert np.array_equal(np.array(image), original)
