"""Download pinned PaddleOCR-VL-1.8-0.9B assets without changing the ROCm install."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from manga_translator import config,paddle_vl


if __name__=='__main__':
    from huggingface_hub import snapshot_download
    from manga_translator.text_gate import Detector
    Detector()
    snapshot_download(paddle_vl.REPO,revision=paddle_vl.REVISION,
        allow_patterns=['*.json','*.safetensors','*.model','*.jinja'])
    print('PaddleOCR-VL-1.8-0.9B ready. Restart the app and select the new OCR model.')
