"""Optional local LaMa fill; paste back only explicitly selected mask pixels."""
import hashlib
import os
import threading
import uuid
from pathlib import Path
import cv2
import httpx
import numpy as np
from . import config

MODEL_URL = 'https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt'
MODEL_MD5 = 'e3aa4aaa15225a33ec84f9f4bc47e500'
_model = None
_device = None
_lock = threading.RLock()


def unload():
    global _model, _device
    with _lock:
        _model = _device = None


def model_path(progress, cancel_token):
    custom = os.environ.get('LAMA_MODEL', '').strip()
    if custom:
        target = Path(custom).expanduser().resolve()
        if not target.is_file():
            raise RuntimeError('LAMA_MODEL에 지정한 TorchScript 모델 파일을 찾을 수 없습니다.')
        return target
    target = config.MODELS / 'inpainting' / 'big-lama.pt'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        with target.open('rb') as file:
            if hashlib.file_digest(file, 'md5').hexdigest() == MODEL_MD5:
                return target
        raise RuntimeError('캐시된 LaMa 모델이 손상되었습니다. models/inpainting/big-lama.pt를 삭제한 뒤 다시 시도하세요.')
    temporary = target.with_suffix('.' + uuid.uuid4().hex + '.download')
    try:
        progress('LaMa 모델 다운로드 중 · 최초 1회')
        digest, size = hashlib.md5(), 0
        with httpx.Client(timeout=httpx.Timeout(120, connect=10), follow_redirects=True, trust_env=False) as client:
            from contextlib import nullcontext
            tracking = cancel_token.track(client.close) if cancel_token else nullcontext()
            with tracking, client.stream('GET', MODEL_URL) as response, temporary.open('wb') as file:
                response.raise_for_status()
                for chunk in response.iter_bytes(1024*1024):
                    if cancel_token:
                        cancel_token.check()
                    size += len(chunk)
                    if size > 512*1024*1024:
                        raise RuntimeError('LaMa 모델 다운로드 크기 제한을 초과했습니다.')
                    digest.update(chunk)
                    file.write(chunk)
                    progress(f'LaMa 모델 다운로드 중 · {size//(1024*1024)} MB')
        if digest.hexdigest() != MODEL_MD5:
            raise RuntimeError('LaMa 모델 다운로드 검증에 실패했습니다. 다시 시도하세요.')
        temporary.replace(target)
        return target
    except Exception as exc:
        if cancel_token:
            cancel_token.check()
        raise RuntimeError(f'LaMa 모델을 준비하지 못했습니다. 인터넷 연결 또는 LAMA_MODEL 경로를 확인하세요. ({exc})') from exc
    finally:
        temporary.unlink(missing_ok=True)


def _infer(model, device, rgb, mask):
    import torch
    height, width = rgb.shape[:2]
    scale = min(1., 1024/max(height, width))
    small_width, small_height = max(1, round(width*scale)), max(1, round(height*scale))
    image = cv2.resize(rgb, (small_width, small_height), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
    # Area resampling retains thin selected strokes at reduced resolutions.
    selected = cv2.resize(mask.astype(np.float32), (small_width, small_height), interpolation=cv2.INTER_AREA) if scale < 1 else mask
    pad_h, pad_w = (-small_height) % 8, (-small_width) % 8
    image = np.pad(image, ((32, 32+pad_h), (32, 32+pad_w), (0, 0)), mode='symmetric')
    selected = np.pad((selected > 0).astype(np.float32), ((32, 32+pad_h), (32, 32+pad_w)))
    values = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).to(device=device, dtype=torch.float32)/255
    mask_values = torch.from_numpy(selected).unsqueeze(0).unsqueeze(0).to(device=device)
    with torch.inference_mode():
        output = model(values, mask_values)[0].permute(1, 2, 0).detach().cpu().numpy()
    output = np.clip(output[32:32+small_height, 32:32+small_width]*255, 0, 255).astype(np.uint8)
    return cv2.resize(output, (width, height), interpolation=cv2.INTER_CUBIC) if scale < 1 else output


def fill(rgb, mask, progress=lambda message: None, cancel_token=None):
    global _model, _device
    if not np.any(mask):
        return rgb.copy(), ''
    from . import models
    import torch
    with models.MODEL_LOCK, _lock:
        warning = ''
        if cancel_token:
            cancel_token.check()
        if _model is None:
            models.unload()
            path = model_path(progress, cancel_token)
            progress('LaMa AI 채우기 모델 로드 중')
            # Load on CPU first so unsupported GPU FFT operations can fall back.
            _model = torch.jit.load(str(path), map_location='cpu').eval()
            _device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            try:
                _model.to(_device)
            except RuntimeError:
                _device = 'cpu'
                _model.to('cpu')
                warning = 'LaMa GPU 모델 로드 실패 · CPU로 처리했습니다.'
        progress('LaMa AI로 선택한 글자 복원 중')
        try:
            restored = _infer(_model, _device, rgb, mask)
        except RuntimeError:
            if _device == 'cpu':
                raise
            if cancel_token:
                cancel_token.check()
            progress('LaMa GPU 연산을 지원하지 않아 CPU로 다시 처리 중')
            _device = 'cpu'
            _model.to('cpu')
            torch.cuda.empty_cache()
            restored = _infer(_model, _device, rgb, mask)
            warning = 'LaMa GPU 연산 실패 · CPU로 처리했습니다.'
        if cancel_token:
            cancel_token.check()
        result = rgb.copy()
        result[mask > 0] = restored[mask > 0]
        return result, warning
