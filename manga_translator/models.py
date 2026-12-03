import gc
import re
import threading

import cv2
import numpy as np
from PIL import Image

from . import config
from .geometry import refine_bubble, has_bubble_interior
from .negative_text import detect_negative_text, merge_negative_candidates
from . import inpainting
from .text_evidence import has_text_layout

MODEL_LOCK = threading.RLock()
_detector = None
_ocr = None


def device():
    import torch
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def detector():
    global _detector
    if _detector is None:
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO, settings
        settings.update({'sync': False})
        path = hf_hub_download(config.BUBBLE_REPO, 'model.pt', revision=config.BUBBLE_REVISION)
        _detector = YOLO(path, task='segment')
    return _detector


def detect(image, confidence=.3, size=1024, detailed=True, progress=lambda *args: None, negative_text=True):
    with MODEL_LOCK:
        inpainting.unload()
        model = detector()
        rgb = np.asarray(image)
        width, height = image.size
        windows = [(0, 0, width, height)]
        if detailed and max(width, height) > 1800:
            tile, step = 1280, 1024
            xs = sorted(set(list(range(0, max(1, width - tile + 1), step)) + [max(0, width - tile)]))
            ys = sorted(set(list(range(0, max(1, height - tile + 1), step)) + [max(0, height - tile)]))
            windows += [(x, y, min(width, x + tile), min(height, y + tile)) for y in ys for x in xs]
        candidates = []
        for index, (ox, oy, ex, ey) in enumerate(windows):
            progress(f'말풍선 픽셀 마스크 분석 {index + 1}/{len(windows)}', .08 + .32 * index / len(windows))
            results = model.predict(image.crop((ox, oy, ex, ey)), conf=confidence, imgsz=size,
                                    device=device(), retina_masks=True, verbose=False, half=False)
            result = results[0]
            if result.masks is None:
                continue
            for polygon, box in zip(result.masks.xy, result.boxes):
                coords = polygon + np.array([ox, oy])
                if len(coords) < 3:
                    continue
                # Reject partial bubbles cut by an internal tile edge.
                if index and ((ox > 0 and coords[:, 0].min() < ox + 3) or
                              (oy > 0 and coords[:, 1].min() < oy + 3) or
                              (ex < width and coords[:, 0].max() > ex - 3) or
                              (ey < height and coords[:, 1].max() > ey - 3)):
                    continue
                x1 = max(0, int(coords[:, 0].min()) - 12)
                y1 = max(0, int(coords[:, 1].min()) - 12)
                x2 = min(width, int(np.ceil(coords[:, 0].max())) + 13)
                y2 = min(height, int(np.ceil(coords[:, 1].max())) + 13)
                if (x2 - x1) * (y2 - y1) < 100:
                    continue
                mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
                cv2.fillPoly(mask, [(coords - [x1, y1]).round().astype(np.int32)], 255)
                crop = rgb[y1:y2, x1:x2]
                mask, refined = refine_bubble(crop, mask)
                if not has_bubble_interior(crop, mask):
                    continue
                if not has_text_layout(crop, mask, float(box.conf.item())):
                    continue
                candidates.append({'bbox': [x1, y1, x2, y2], 'bubble': mask,
                                   'confidence': float(box.conf.item()), 'refined': refined})
        kept = []
        for candidate in sorted(candidates, key=lambda c: -c['confidence']):
            if not any(_mask_iou(candidate, other) > .45 for other in kept):
                kept.append(candidate)
        if negative_text:
            kept = merge_negative_candidates(kept, detect_negative_text(rgb, progress))
        return kept


def _mask_iou(a, b):
    ax, ay, ar, ab = a['bbox']
    bx, by, br, bb = b['bbox']
    x, y, right, bottom = max(ax, bx), max(ay, by), min(ar, br), min(ab, bb)
    if right <= x or bottom <= y:
        return 0
    intersection = np.count_nonzero((a['bubble'][y-ay:bottom-ay, x-ax:right-ax] > 0) &
                                    (b['bubble'][y-by:bottom-by, x-bx:right-bx] > 0))
    return intersection / max(1, np.count_nonzero(a['bubble']) + np.count_nonzero(b['bubble']) - intersection)


def ocr(image):
    global _ocr
    with MODEL_LOCK:
        inpainting.unload()
        import torch
        if _ocr is None:
            from huggingface_hub import hf_hub_download
            from transformers import ViTImageProcessor, VisionEncoderDecoderModel, BertTokenizer
            processor = ViTImageProcessor.from_pretrained(config.OCR_REPO, revision=config.OCR_REVISION)
            # Only decoding is needed; Japanese word segmentation is unnecessary.
            vocab = hf_hub_download(config.OCR_REPO, 'vocab.txt', revision=config.OCR_REVISION)
            tokenizer = BertTokenizer(vocab_file=vocab, do_lower_case=False)
            model = VisionEncoderDecoderModel.from_pretrained(config.OCR_REPO, revision=config.OCR_REVISION,
                                                              attn_implementation='eager').to(device()).eval()
            _ocr = processor, tokenizer, model
        processor, tokenizer, model = _ocr
        values = processor(images=image.convert('L').convert('RGB'), return_tensors='pt').pixel_values
        with torch.inference_mode():
            tokens = model.generate(values.to(model.device), max_new_tokens=180, num_beams=1)
        text = tokenizer.decode(tokens[0], skip_special_tokens=True)
        return re.sub(r'\s+', '', text).replace('…', '...')


def unload():
    """Release image models before Ollama loads a larger translation model."""
    global _detector, _ocr
    with MODEL_LOCK:
        inpainting.unload()
        _detector = _ocr = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
