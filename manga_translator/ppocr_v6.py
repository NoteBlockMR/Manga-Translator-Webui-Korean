"""Official PP-OCRv6 medium recognition weights, without replacing ROCm torch.

Preprocessing and CTC decoding follow PaddleX's text recognition processors
(Apache-2.0). ONNX Runtime uses CPU explicitly; no CUDA/Paddle install is needed.
"""
import math
import os

import cv2
import numpy as np
from PIL import Image

from . import config

REPO = 'PaddlePaddle/PP-OCRv6_medium_rec_onnx'
REVISION = '50c7eacafc52fa7bcf4194e8cd08e46f8558504b'


def horizontalize(image):
    """Reflow an upright Japanese vertical line, keeping each glyph upright."""
    rgb = np.array(image.convert('RGB'))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, ink_x = np.nonzero(gray < 180)
    if not len(ink_x):
        return image
    # OCR adds white padding around a line. Including that padding in the cell
    # estimate can fuse two short kana such as こ + こ into one 三-like glyph.
    glyph_width = int(ink_x.max()-ink_x.min()+1)
    active = np.any(gray < 180, axis=1)
    spans, start = [], None
    for row, value in enumerate(np.r_[active, False]):
        if value and start is None:
            start = row
        if not value and start is not None:
            spans.append([start, row])
            start = None
    merged = []
    for top, bottom in spans:
        if (merged and merged[-1][1]-merged[-1][0] < glyph_width*.5 and
                bottom-merged[-1][0] <= glyph_width*1.05 and top-merged[-1][1] <= glyph_width*.55):
            merged[-1][1] = bottom
        else:
            merged.append([top, bottom])
    if not merged:
        return image
    cells = []
    height = max(glyph_width, max(b-t for t, b in merged))+6
    for top, bottom in merged:
        _, xs = np.nonzero(gray[top:bottom] < 180)
        left, right = int(xs.min()), int(xs.max())+1
        # Japanese small kana still have a full-width advance. Shrinking their
        # cell can make っ look like a normal つ to the recognition model.
        cell = Image.new('RGB', (height, height), 'white')
        cell.paste(image.crop((left, top, right, bottom)), ((height-right+left)//2, height-bottom+top-3))
        cells.append(cell)
    strip = Image.new('RGB', (sum(c.width for c in cells), height), 'white')
    x = 0
    for cell in cells:
        strip.paste(cell, (x, 0))
        x += cell.width
    return strip


def prepare(image):
    rgb = np.array(image.convert('RGB'))
    h, w = rgb.shape[:2]
    target = min(3200, max(320, math.ceil(48*w/h)))
    resized_w = min(target, math.ceil(48*w/h))
    # Paddle's DecodeImage uses BGR, followed by normalization to [-1, 1].
    resized = cv2.resize(rgb[:, :, ::-1], (resized_w, 48)).astype(np.float32)
    tensor = np.zeros((1, 3, 48, target), np.float32)
    tensor[0, :, :, :resized_w] = (resized.transpose(2, 0, 1)/255.-.5)/.5
    return tensor


def decode(probabilities, characters):
    values = np.asarray(probabilities)
    if values.ndim != 3 or values.shape[0] != 1 or values.shape[2] != len(characters):
        raise RuntimeError('PP-OCRv6 출력과 문자 사전의 형식이 일치하지 않습니다.')
    indices = values[0].argmax(axis=-1)
    keep = (indices != 0) & np.r_[True, indices[1:] != indices[:-1]]
    return ''.join(characters[int(index)] for index in indices[keep])


class Recognizer:
    def __init__(self):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError('PP-OCRv6 실행 패키지가 없습니다. setup-ocr.bat을 실행해 주세요.') from exc
        import yaml
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(REPO, 'inference.onnx', revision=REVISION)
        metadata = hf_hub_download(REPO, 'inference.yml', revision=REVISION)
        with open(metadata, encoding='utf-8') as stream:
            info = yaml.safe_load(stream)
        if info['Global']['model_name'] != 'PP-OCRv6_medium_rec':
            raise RuntimeError('선택한 파일이 PP-OCRv6 medium 모델이 아닙니다.')
        self.characters = ['blank']+info['PostProcess']['character_dict']+[' ']
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(8, os.cpu_count() or 1)
        self.session = ort.InferenceSession(weights, sess_options=options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, image):
        if image.height > image.width*1.5:
            image = horizontalize(image)
        output = self.session.run(None, {self.input_name: prepare(image)})
        return decode(output[0], self.characters)
