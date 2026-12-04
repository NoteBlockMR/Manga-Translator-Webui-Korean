"""Persistent JSON-lines PaddleOCR-VL 1.6 worker for the ROCm environment."""
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))


def main():
    import contextlib
    import faulthandler
    faulthandler.dump_traceback_later(120, repeat=True, file=sys.stderr)
    import torch
    from PIL import Image
    from manga_translator import config, paddle_vl
    if not torch.cuda.is_available():
        raise RuntimeError('PaddleOCR-VL GPU OCR에 사용할 ROCm GPU가 없습니다.')
    with contextlib.redirect_stdout(sys.stderr):
        print('Loading pinned PaddleOCR-VL 1.6...', file=sys.stderr, flush=True)
        model,processor=paddle_vl.load()
        print('PaddleOCR-VL ready.', file=sys.stderr, flush=True)
    runtime=dict(device='cuda:0',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                 hip=torch.version.hip,repo=paddle_vl.REPO,revision=paddle_vl.REVISION)
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps(dict(ready=True,runtime=runtime),ensure_ascii=True),flush=True)
    for line in sys.stdin:
        try:
            request=json.loads(line)
            with Image.open(io.BytesIO(base64.b64decode(request['image'],validate=True))) as source:
                image=source.convert('RGB')
            torch.cuda.reset_peak_memory_stats()
            with contextlib.redirect_stdout(sys.stderr):
                text=paddle_vl.recognize(model,processor,image,request.get('task','ocr'))
            torch.cuda.synchronize()
            measured = dict(runtime, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved())
            print(json.dumps(dict(ok=True,text=text,runtime=measured),ensure_ascii=True),flush=True)
        except Exception as exc:
            print(json.dumps(dict(ok=False,error=str(exc)),ensure_ascii=True),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps(dict(ok=False,error=str(exc)),ensure_ascii=True),flush=True)
        raise SystemExit(1)
