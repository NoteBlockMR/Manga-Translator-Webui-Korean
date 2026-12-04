"""A persistent OCR worker keeps Transformers 5 separate from MangaOCR's 4.x."""
import atexit
import base64
import io
import json
import os
import queue
import subprocess
import threading
import time

from . import config

REPO = 'PaddlePaddle/PP-OCRv6_medium_rec_safetensors'
REVISION = '024cad6a831de75c2c3c26e711ba8c4a82ccd24b'


class NoTextDetected(RuntimeError):
    """The spotting precheck found no writing in an automatic OCR crop."""


class OCRRegionError(RuntimeError):
    """Recoverable inference failure confined to the current crop."""


def fuse_inference_batchnorm(model):
    """Fold eval BN into Conv on CPU, avoiding Windows ROCm BN JIT errors."""
    import torch
    model.eval()
    for module in list(model.modules()):
        conv, norm = getattr(module, 'convolution', None), getattr(module, 'normalization', None)
        if isinstance(conv, torch.nn.Conv2d) and isinstance(norm, torch.nn.BatchNorm2d):
            module.convolution = torch.nn.utils.fusion.fuse_conv_bn_eval(conv, norm)
            module.normalization = torch.nn.Identity()
    return model


class Recognizer:
    def __init__(self, worker_script='ocr_gpu_worker.py', task='ocr'):
        self.task = task
        self.response_timeout = 120 if worker_script=='paddle_vl_worker.py' else 300
        self.ready = worker_script != 'paddle_vl_worker.py'
        python = config.ROOT/'.venv-ocr'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not python.is_file():
            raise RuntimeError('GPU OCR 환경이 없습니다. setup-ocr.bat을 실행하거나 PP-OCRv6 CPU를 선택하세요.')
        env = dict(os.environ, PYTHONUTF8='1', HF_HUB_DISABLE_PROGRESS_BARS='1', TOKENIZERS_PARALLELISM='false')
        self.log = (config.DATA/'ocr_gpu.log').open('a', encoding='utf-8')
        self.process = subprocess.Popen([str(python), '-X', 'utf8', '-u', str(config.ROOT/'scripts'/worker_script)],
            cwd=config.ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            encoding='utf-8', creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.responses = queue.Queue()
        self.runtime = {}
        threading.Thread(target=self._read, daemon=True).start()
        atexit.register(self.close)

    def _read(self):
        try:
            for line in self.process.stdout:
                self.responses.put(line)
        finally:
            self.responses.put(None)

    def __call__(self, image, cancel_token=None):
        stream = io.BytesIO()
        image.convert('RGB').save(stream, format='PNG')
        payload = {'image': base64.b64encode(stream.getvalue()).decode('ascii'), 'task': self.task,
                   'memory_mode': getattr(self, 'memory_mode', 'low'), 'check_text':getattr(self,'check_text',False),
                   'progress_events':True}
        try:
            # A large PNG can fill the Windows stdin pipe while model loading
            # is still in progress. Wait for readiness before writing it.
            if not self.ready:
                deadline = time.monotonic()+300
                while not self.ready:
                    if cancel_token:
                        cancel_token.check()
                    if time.monotonic() > deadline:
                        raise RuntimeError('PaddleOCR-VL 모델 준비 시간이 초과되었습니다. OCR 로그를 확인하세요.')
                    try:
                        line = self.responses.get(timeout=.2)
                    except queue.Empty:
                        continue
                    if line is None:
                        raise RuntimeError('PaddleOCR-VL 준비 중 프로세스가 종료되었습니다.')
                    status = json.loads(line)
                    if status.get('ready') is not True:
                        raise RuntimeError(status.get('error', 'PaddleOCR-VL 준비 응답이 올바르지 않습니다.'))
                    self.ready = True
                    self.runtime = status.get('runtime', {})
            self.process.stdin.write(json.dumps(payload)+'\n')
            self.process.stdin.flush()
            deadline = time.monotonic()+getattr(self,'response_timeout',300)
            while True:
                if cancel_token:
                    cancel_token.check()
                if time.monotonic() > deadline:
                    raise OCRRegionError('현재 영역의 GPU OCR 응답 시간이 초과되었습니다. data/ocr_gpu.log를 확인하세요.')
                try:
                    line = self.responses.get(timeout=.2)
                    if line is not None:
                        event = json.loads(line)
                        if event.get('event') == 'progress':
                            callback = getattr(self, 'progress_callback', None)
                            if callback:
                                callback(event.get('message', 'OCR 처리 중'))
                            continue
                    break
                except queue.Empty:
                    continue
            if line is None:
                raise OCRRegionError('현재 영역 처리 중 GPU OCR 프로세스가 종료되었습니다. data/ocr_gpu.log를 확인하세요.')
            result = json.loads(line)
            if not result.get('ok'):
                if result.get('error_code') == 'no_text':
                    raise NoTextDetected(result.get('error', '글자 위치를 찾지 못했습니다.'))
                if result.get('error_code') == 'region_error':
                    raise OCRRegionError(result.get('error', '이 영역의 OCR에 실패했습니다.'))
                raise RuntimeError('GPU OCR 실행 실패: '+result.get('error', '알 수 없는 오류'))
            self.runtime = result['runtime']
            return result['text']
        except NoTextDetected:
            raise
        except BaseException:
            self.close()
            raise

    def close(self):
        process = self.process
        if process.poll() is None:
            try:
                process.stdin.close()
                process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                if os.name == 'nt':
                    subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
                else:
                    process.kill()
                process.wait()
        if not self.log.closed:
            self.log.close()
        atexit.unregister(self.close)
