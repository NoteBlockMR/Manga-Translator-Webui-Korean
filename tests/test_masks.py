import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_translator.config import font_path
from manga_translator.geometry import extract_ink, refine_bubble, safe_mask, dark_background, has_bubble_interior
from manga_translator.rendering import compose_region, wrap_text


def test_flat_erase_removes_thick_solid_strokes_in_both_polarities():
    # This connected glyph exceeds the old 18% component-size limit. Its solid
    # centre also used to be omitted by the adaptive threshold.
    rgb = np.full((120, 100, 3), 255, np.uint8)
    rgb[15:45, 12:88] = 0
    bubble = np.full((120, 100), 255, np.uint8)
    for image in (rgb, 255-rgb):
        ink = extract_ink(image, bubble)
        assert np.all(ink[15:45, 12:88] > 0)
        output, warning = compose_region(image, bubble, ink, '', erase_only=True)
        assert not warning
        expected = int(image[10, 10, 0])
        assert np.all(output == expected)


def test_flat_erase_preserves_outline_and_all_unselected_pixels():
    rgb, initial = bubble_fixture()
    bubble, _ = refine_bubble(rgb, initial)
    ink = extract_ink(rgb, bubble)
    output, warning = compose_region(rgb, bubble, ink, '', erase_only=True)
    assert not warning
    assert np.all(output[ink > 0] == 255)
    assert np.array_equal(output[ink == 0], rgb[ink == 0])


def test_auto_erase_does_not_flatten_a_textured_background():
    from manga_translator.rendering import erase_region
    rgb = np.tile(np.arange(100, dtype=np.uint8)[None, :, None], (100, 1, 3)) + 100
    ink = np.zeros((100, 100), np.uint8)
    ink[40:60, 45:55] = 255
    rgb[ink > 0] = 0
    bubble = np.full((100, 100), 255, np.uint8)
    output, warning = erase_region(rgb, bubble, ink, 3, 'auto', lambda _: None, None)
    assert warning
    assert np.array_equal(output[ink == 0], rgb[ink == 0])
    assert np.ptp(output[45, 45:55, 0]) > 0


def bubble_fixture():
    image = Image.new('RGB', (240, 320), '#a8bbc9')
    draw = ImageDraw.Draw(image)
    draw.ellipse((20, 15, 220, 300), fill='white', outline='black', width=4)
    draw.text((75, 120), 'AB\nCD', fill='black', font=ImageFont.truetype(font_path(), 24))
    truth = np.zeros((320, 240), np.uint8)
    cv2.ellipse(truth, (120, 157), (95, 136), 0, 0, 360, 255, -1)
    return np.array(image), truth


def test_refinement_snaps_to_interior_without_selecting_background():
    image, initial = bubble_fixture()
    refined, changed = refine_bubble(image, initial)
    assert changed
    assert refined[150, 120] == 255
    assert not np.any(refined[:, :20])
    assert not np.any(refined[:15])
    assert np.count_nonzero(refined) / np.count_nonzero(initial) > .9


def test_render_preserves_every_pixel_outside_protected_bubble():
    image, initial = bubble_fixture()
    bubble, _ = refine_bubble(image, initial)
    ink = extract_ink(image, bubble)
    assert np.count_nonzero(ink) > 100
    output, warning = compose_region(image, bubble, ink, '안녕하세요.\n함께 가요!')
    safe = safe_mask(bubble)
    assert np.array_equal(output[safe == 0], image[safe == 0])
    assert np.count_nonzero(output != image) > 100
    # Outline is retained even near the curved top and sides.
    outline = np.all(image == 0, axis=2) & (safe == 0)
    assert np.array_equal(output[outline], image[outline])


def test_empty_translation_and_unfittable_text_preserve_source():
    image, mask = bubble_fixture()
    ink = extract_ink(image, mask)
    for text in ('', '아' * 20000):
        result, warning = compose_region(image, mask, ink, text)
        assert warning
        assert np.array_equal(result, image)


def test_ink_never_leaves_the_protected_interior():
    image, bubble = bubble_fixture()
    ink = extract_ink(image, bubble, margin=8, expansion=4)
    assert not np.any(ink[safe_mask(bubble, 8) == 0])


def test_korean_words_are_kept_whole_when_each_word_fits():
    font = ImageFont.truetype(font_path(), 30)
    lines = wrap_text('오늘은 날씨가 정말 좋네요.', font, 135)
    assert lines == ['오늘은', '날씨가', '정말', '좋네요.']


def test_negative_bubble_keeps_the_same_boundary_and_ink_geometry():
    image, initial = bubble_fixture()
    negative = 255-image
    normal_mask, _ = refine_bubble(image, initial)
    negative_mask, _ = refine_bubble(negative, initial)
    assert np.array_equal(normal_mask, negative_mask)
    assert has_bubble_interior(negative, negative_mask)
    assert dark_background(negative, negative_mask)
    assert np.array_equal(extract_ink(image, normal_mask), extract_ink(negative, negative_mask))


def test_negative_bubble_renders_bright_translation_and_keeps_original_background():
    image, initial = bubble_fixture()
    negative = 255-image
    untouched = negative.copy()
    bubble, _ = refine_bubble(negative, initial)
    ink = extract_ink(negative, bubble)
    rendered, _ = compose_region(negative, bubble, ink, '밝은 글자를 유지해요.')
    safe = safe_mask(bubble)
    assert np.array_equal(negative, untouched)
    assert np.array_equal(rendered[safe == 0], negative[safe == 0])
    # Bright pixels drawn over formerly black background prove the new glyphs
    # are bright rather than invisible dark text on a black balloon.
    blank = (safe > 0) & (ink == 0) & np.all(negative < 16, axis=2)
    assert np.count_nonzero(blank & np.all(rendered > 200, axis=2)) > 20
