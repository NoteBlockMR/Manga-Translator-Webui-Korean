"""JSON-lines worker. stdout is protocol only; diagnostics go to stderr."""
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manga_translator import config
from manga_translator.ppocr_gpu import REPO, REVISION, fuse_inference_batchnorm
from manga_translator.ppocr_v6 import horizontalize


def main():
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForTextRecognition
    if not torch.cuda.is_available():
        raise RuntimeError('ROCm GPU를 사용할 수 없습니다. 드라이버와 setup.bat 설치를 확인하세요.')
    processor = AutoImageProcessor.from_pretrained(REPO, revision=REVISION)
    model = AutoModelForTextRecognition.from_pretrained(REPO, revision=REVISION, attn_implementation='eager')
    model = fuse_inference_batchnorm(model).to('cuda:0').eval()
    runtime = dict(device=str(next(model.parameters()).device), gpu=torch.cuda.get_device_name(0),
                   torch=torch.__version__, hip=torch.version.hip, repo=REPO, revision=REVISION)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with Image.open(io.BytesIO(base64.b64decode(request['image'], validate=True))) as source:
                image = source.convert('RGB')
            if image.height > image.width*1.5:
                image = horizontalize(image)
            inputs = processor(images=image, return_tensors='pt').to('cuda:0')
            with torch.inference_mode():
                outputs = model(**inputs)
            torch.cuda.synchronize()
            text = processor.post_process_text_recognition(outputs)[0]['text']
            print(json.dumps(dict(ok=True, text=text, runtime=runtime), ensure_ascii=True), flush=True)
        except Exception as exc:
            print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=True), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=True), flush=True)
        raise SystemExit(1)
