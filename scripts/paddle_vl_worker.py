"""Persistent JSON-lines PaddleOCR-VL-1.8-0.9B worker for the ROCm environment."""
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
    import time
    from PIL import Image
    from manga_translator import config, paddle_vl
    if not torch.cuda.is_available():
        raise RuntimeError('PaddleOCR-VL GPU OCR에 사용할 ROCm GPU가 없습니다.')
    paddle_vl.limit_allocator(torch,'low')
    with contextlib.redirect_stdout(sys.stderr):
        print('Loading '+paddle_vl.MODEL_NAME+'...', file=sys.stderr, flush=True)
        model,processor=paddle_vl.load()
        print('PaddleOCR-VL ready.', file=sys.stderr, flush=True)
    runtime=dict(device='cuda:0',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                 hip=torch.version.hip,repo=paddle_vl.REPO,revision=paddle_vl.REVISION)
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps(dict(ready=True,runtime=runtime),ensure_ascii=True),flush=True)
    events_enabled=False
    def progress(message):
        if events_enabled:
            print(json.dumps(dict(event='progress',message=message),ensure_ascii=True),file=sys.__stdout__,flush=True)
    for line in sys.stdin:
        try:
            request=json.loads(line)
            events_enabled=bool(request.get('progress_events'))
            with Image.open(io.BytesIO(base64.b64decode(request['image'],validate=True))) as source:
                image=source.convert('RGB')
            torch.cuda.reset_peak_memory_stats()
            started=time.monotonic()
            task=request.get('task','ocr')
            mode=request.get('memory_mode','low')
            print(f'Start {task}: {image.width}x{image.height}, memory={mode}',file=sys.stderr,flush=True)
            with contextlib.redirect_stdout(sys.stderr):
                if task=='ocr' and (request.get('check_text') or max(image.size)>min(image.size)*4):
                    side=max(image.size)
                    canvas=Image.new('RGB',(max(image.width,(side+2)//3),max(image.height,(side+2)//3)),'white')
                    canvas.paste(image,((canvas.width-image.width)//2,(canvas.height-image.height)//2))
                    progress('글자 위치 먼저 확인 중')
                    spotted=paddle_vl.recognize(model,processor,canvas,'spotting',mode,progress)
                    if not paddle_vl.parse_spots(spotted):
                        torch.cuda.empty_cache()
                        print(json.dumps(dict(ok=False,error_code='no_text',error='좁은 OCR 후보에서 글자 위치를 찾지 못했습니다.'),ensure_ascii=True),file=sys.__stdout__,flush=True)
                        continue
                progress('원문 추론 준비 중' if task=='ocr' else '글자 위치 추론 준비 중')
                text=paddle_vl.recognize(model,processor,image,task,mode,progress)
            torch.cuda.synchronize()
            measured = dict(runtime, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved())
            torch.cuda.empty_cache()
            measured.update(idle_allocated_bytes=torch.cuda.memory_allocated(), idle_reserved_bytes=torch.cuda.memory_reserved())
            measured['allocator_limit_bytes']=(4 if mode=='low' else 8)*1024**3
            measured['input_tensor']=getattr(model,'_ocr_input_stats',{})
            print(f'End {task}: {time.monotonic()-started:.1f}s',file=sys.stderr,flush=True)
            print(json.dumps(measured,ensure_ascii=True),file=sys.stderr,flush=True)
            print(json.dumps(dict(ok=True,text=text,runtime=measured),ensure_ascii=True),flush=True)
        except Exception as exc:
            print(json.dumps(dict(ok=False,error=str(exc)),ensure_ascii=True),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(json.dumps(dict(ok=False,error=str(exc)),ensure_ascii=True),flush=True)
        raise SystemExit(1)
