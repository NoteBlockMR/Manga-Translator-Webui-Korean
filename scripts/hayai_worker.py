"""Isolated Hayai JSON-lines worker. Keep stdout free of diagnostics."""
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import contextlib
    import torch
    from PIL import Image
    from manga_translator import hayai
    if not torch.cuda.is_available():
        raise RuntimeError('Hayai GPU OCR에 사용할 ROCm GPU가 없습니다.')
    with contextlib.redirect_stdout(sys.stderr):
        model, processor = hayai.load()
    runtime = dict(device='cuda:0', gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   hip=torch.version.hip, repo=hayai.REPO, revision=hayai.REVISION)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with Image.open(io.BytesIO(base64.b64decode(request['image'], validate=True))) as source:
                image = source.convert('RGB')
            with contextlib.redirect_stdout(sys.stderr):
                text = hayai.recognize(model, processor, image)
            torch.cuda.synchronize()
            print(json.dumps(dict(ok=True, text=text, runtime=runtime), ensure_ascii=True), flush=True)
        except Exception as exc:
            print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=True), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=True), flush=True)
        raise SystemExit(1)
