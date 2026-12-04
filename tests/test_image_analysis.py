from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw

from manga_translator import models
from manga_translator.image_analysis import optimized_copy, analysis_windows


def test_jpeg_resize_only_changes_analysis_copy():
    image = Image.new('RGB', (200, 300), 'white')
    ImageDraw.Draw(image).text((20, 20), 'ABC', fill='black')
    original = image.tobytes()
    converted = optimized_copy(image, 'jpg_light')
    assert converted.format == 'JPEG' and converted.size == (170, 255)
    assert image.size == (200, 300) and image.tobytes() == original
    assert optimized_copy(image, 'original').tobytes() == original


def test_small_tiles_cover_the_page_and_retain_global_context():
    windows = analysis_windows(2100, 1900, 768)
    assert windows[0] == (0, 0, 2100, 1900)
    coverage = np.zeros((1900, 2100), bool)
    for x, y, r, b in windows[1:]:
        assert 0 < r-x <= 768 and 0 < b-y <= 768
        coverage[y:b, x:r] = True
    assert coverage.all() and len(windows) == len(set(windows))


def test_resized_detector_coordinates_are_mapped_back_to_original_pixels(monkeypatch):
    monkeypatch.setattr(models, 'device', lambda: 'cpu')
    def bubble_predict(*args, **kwargs):
        assert 'half' not in kwargs and kwargs['quantize'] == 32
        return [SimpleNamespace(masks=None)]
    monkeypatch.setattr(models, 'detector', lambda: SimpleNamespace(predict=bubble_predict))
    def predict(image, **kwargs):
        assert image.size == (85, 204)
        box = SimpleNamespace(xyxy=np.array([[17., 17., 34., 170.]]), conf=np.array(.95))
        return [SimpleNamespace(boxes=[box])]
    monkeypatch.setattr(models, '_text_detector', SimpleNamespace(predict=predict))
    image = Image.new('RGB', (100, 240), 'white')
    # Real glyph pixels are required now; a white detector box is rejected.
    ImageDraw.Draw(image).text((22, 30), 'ABC', fill='black')
    result = models.detect(image, analysis_profile='jpg_light')
    assert len(result) == 1 and result[0]['text_bbox'] == [20, 20, 40, 200]
