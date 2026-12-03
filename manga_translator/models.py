import gc
import re
import threading

import cv2
import numpy as np
from PIL import Image

from . import config
from .geometry import refine_bubble, has_bubble_interior
from . import inpainting
from .text_evidence import has_text_layout
from .text_regions import group_lines, reconcile_balloons, deduplicate_regions
from .ocr_cleanup import normalize_japanese_ocr
from .color_text import detect_color_text, combine_color_regions
from .outlined_text import detect_outlined_vertical
from .dark_text import detect_dark_text
from .enclosed_text import recover_enclosed_anchors

MODEL_LOCK = threading.RLock()
_detector = None
_ocr = None
_text_detector = None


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


def detect(image, confidence=.3, size=1024, detailed=True, progress=lambda *args: None, negative_text=True, separate_vertical_lines=False):
    global _text_detector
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
        progress('학습된 만화 글자 모델 준비 중', .35)
        if _text_detector is None:
            from huggingface_hub import hf_hub_download
            from ultralytics import YOLO
            path=hf_hub_download(config.TEXT_REPO,'manga-text-detector.pt',revision=config.TEXT_REVISION)
            _text_detector=YOLO(path)
        lines=[]
        for index,(ox,oy,ex,ey) in enumerate(windows):
            progress(f'실제 글자 영역 교차 확인 {index+1}/{len(windows)}', .36+.04*index/len(windows))
            result=_text_detector.predict(image.crop((ox,oy,ex,ey)),conf=min(.25,confidence),imgsz=size,device=device(),verbose=False)[0]
            for box in result.boxes:
                x,y,r,b=box.xyxy[0].tolist()
                coords=[max(0,int(x)+ox),max(0,int(y)+oy),min(width,int(np.ceil(r))+ox),min(height,int(np.ceil(b))+oy)]
                if coords[2]-coords[0]<3 or coords[3]-coords[1]<5:continue
                if index and ((ox>0 and x<3) or (oy>0 and y<3) or (ex<width and r>ex-ox-3) or (ey<height and b>ey-oy-3)):continue
                if any(_box_overlap(coords,other['bbox'])>.9 for other in lines):continue
                lines.append({'bbox':coords,'confidence':float(box.conf.item())})
        kept += recover_enclosed_anchors(rgb, lines, kept)
        blocks=group_lines(lines,rgb,kept,separate_vertical_lines)
        regions=reconcile_balloons(kept,blocks,rgb,negative_text,min_confidence=max(.82,confidence))
        if negative_text:
            outlined = detect_outlined_vertical(rgb, lines)
            regions = combine_color_regions(regions, outlined)
        regions = combine_color_regions(regions, detect_dark_text(rgb))
        return deduplicate_regions(combine_color_regions(regions,detect_color_text(rgb)))


def _box_overlap(a,b):
    x,y,r,bottom=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    intersection = max(0,r-x)*max(0,bottom-y)
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/max(1,union)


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
        return normalize_japanese_ocr(re.sub(r'\s+', '', text).replace('…', '...'))


def unload():
    """Release image models before Ollama loads a larger translation model."""
    global _detector, _ocr, _text_detector
    with MODEL_LOCK:
        inpainting.unload()
        _detector = _ocr = _text_detector = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
