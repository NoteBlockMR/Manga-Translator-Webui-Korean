import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
DATA.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
os.environ.setdefault('HF_HOME', str(MODELS / 'huggingface'))
os.environ.setdefault('YOLO_CONFIG_DIR', str(MODELS / 'ultralytics'))
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/')
BUBBLE_REPO = 'kitsumed/yolov8m_seg-speech-bubble'
BUBBLE_REVISION = '72da69887f170d64734b14f3f0fc9e41762d01e0'
TEXT_REPO = 'ogkalu/manga-text-detector-yolov8s'
TEXT_REVISION = '22b5bc82abbb89de0c3abc7c44ce2e04fd55f990'
OCR_REPO = 'kha-white/manga-ocr-base'
OCR_REVISION = 'aa6573bd10b0d446cbf622e29c3e084914df9741'
MAX_PIXELS = 40_000_000
MAX_UPLOAD = 40 * 1024 * 1024


def font_path():
    candidates = [os.environ.get('MANGA_FONT', ''), 'C:/Windows/Fonts/malgun.ttf',
                  '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc']
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError('한국어 폰트를 찾을 수 없습니다. MANGA_FONT에 폰트 경로를 지정해 주세요.')
