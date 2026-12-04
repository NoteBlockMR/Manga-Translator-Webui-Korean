"""Official PaddleOCR-VL-1.8-0.9B weights via native Transformers in the OCR worker."""
REPO = 'PaddlePaddle/PaddleOCR-VL-1.8'
REVISION = 'ca6cbfe01cd8f7a226fdc4d0fcfed35f81695e0f'
MODEL_NAME = 'PaddleOCR-VL-1.8-0.9B'

MEMORY_PROFILES = {
    'low': {'min_pixels':64*28*28, 'ocr':256*28*28, 'spotting':384*28*28, 'tile_size':768},
    'balanced': {'min_pixels':147456, 'ocr':512*28*28, 'spotting':768*28*28, 'tile_size':1024},
}


def limit_allocator(torch, memory_mode):
    """Bound this worker's PyTorch allocator, separately from whole-device use."""
    limit = (4 if memory_mode == 'low' else 8)*1024**3
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., limit/total), device=0)
    return min(limit, total)


def parse_spots(text):
    """Keep normalized quadrilaterals and literal text; fail on malformed output."""
    import re
    value = text.strip()
    if not value:
        return []
    # Official spotting format: literal text followed by eight LOC tokens.
    pattern = re.compile(r'([^<>]*?)((?:<\|LOC_\d+\|>){8})')
    result = []
    end = 0
    for match in pattern.finditer(value):
        prefix = value[end:match.start()].strip()
        if prefix.replace('<|LOC_BEGIN|>', '').replace('<|LOC_SEP|>', '').strip():
            raise ValueError('PaddleOCR-VL 위치 응답 일부를 해석하지 못했습니다.')
        coords = [int(n) for n in re.findall(r'<\|LOC_(\d+)\|>', match[2])]
        literal = match[1].strip()
        x, y = coords[::2], coords[1::2]
        if not literal or any(n<0 or n>1000 for n in coords) or max(x)<=min(x) or max(y)<=min(y):
            raise ValueError('PaddleOCR-VL의 글자 위치 좌표가 올바르지 않습니다.')
        result.append(dict(text=literal, bbox=[min(x),min(y),max(x),max(y)], polygon=coords))
        end = match.end()
    remainder = value[end:].replace('<|LOC_END|>', '').replace('<|LOC_SEP|>', '').strip()
    if not result or remainder:
        raise ValueError('PaddleOCR-VL 위치 응답이 비어 있거나 완성되지 않았습니다.')
    return result


class SpottingBackend:
    model = REPO
    display_name = MODEL_NAME

    def __init__(self, memory_mode='low'):
        self.memory_mode = memory_mode
        self.tile_size = MEMORY_PROFILES[memory_mode]['tile_size']
        self.worker = None
        self.memory = {}

    def spots(self, image, cancel_token):
        from .ppocr_gpu import Recognizer
        if self.worker is None:
            self.worker = Recognizer('paddle_vl_worker.py', task='spotting')
        self.worker.memory_mode = self.memory_mode
        output = self.worker(image, cancel_token)
        for key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
            self.memory['worker_'+key] = max(self.memory.get('worker_'+key, 0), self.worker.runtime.get(key, 0))
        return parse_spots(output)

    def verify(self, image, model=None, context=None, cancel_token=None):
        from PIL import Image
        from .vision_assist import Verdict
        # Extremely thin crops can produce degenerate spotting polygons.
        # Add whitespace without stretching glyphs; coordinates are unused here.
        width, height = image.size
        side = max(width, height)
        if min(width, height)*3 < side:
            canvas = Image.new('RGB', (max(width, (side+2)//3), max(height, (side+2)//3)), 'white')
            canvas.paste(image, ((canvas.width-width)//2, (canvas.height-height)//2))
            image = canvas
        spots = self.spots(image, cancel_token)
        return Verdict(verdict='text' if spots else 'no_text', text=' '.join(s['text'] for s in spots)[:64])

    def discover(self, image, separate_vertical_lines=False, cancel_token=None):
        import numpy as np
        from .vision_assist import Discoveries, TextBox, normalized_box
        from .text_regions import group_lines
        spots = self.spots(image, cancel_token)
        lines = [dict(bbox=normalized_box(s['bbox'], (0,0,image.width,image.height)), confidence=0.) for s in spots]
        blocks = group_lines(lines, np.array(image.convert('RGB')), separate_vertical_lines=separate_vertical_lines) if lines else []
        if len(blocks)>32:
            raise ValueError('PaddleOCR-VL 위치 결과가 한 조각의 영역 한도를 넘었습니다. 기존 결과를 유지합니다.')
        proposals = []
        for block in blocks:
            x,y,r,b = block['bbox']
            excerpts = [s['text'] for s,line in zip(spots,lines)
                        if x<=line['bbox'][0] and y<=line['bbox'][1] and r>=line['bbox'][2] and b>=line['bbox'][3]]
            if not excerpts:continue
            box = [round(x*1000/image.width),round(y*1000/image.height),round(r*1000/image.width),round(b*1000/image.height)]
            proposals.append(TextBox(bbox=box,text=' '.join(excerpts)[:32],direction=block['text_direction'],kind='unknown'))
        return Discoveries(status='ok',regions=proposals)

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None


def load():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor
    path = snapshot_download(REPO, revision=REVISION,
        allow_patterns=['*.json', '*.safetensors', '*.model', '*.jinja'])
    model = AutoModelForImageTextToText.from_pretrained(path,
        trust_remote_code=False, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=False)
    return model, processor


def recognize(model, processor, image, task='ocr', memory_mode='low', progress=None):
    import torch
    if task not in ('ocr', 'spotting'):
        raise ValueError('Unsupported PaddleOCR-VL task.')
    if memory_mode not in MEMORY_PROFILES:
        raise ValueError('Unsupported PaddleOCR-VL memory profile.')
    profile = MEMORY_PROFILES[memory_mode]
    if str(model.device).startswith('cuda'):
        limit_allocator(torch, memory_mode)
    image = image.convert('RGB')
    if task == 'spotting' and max(image.size) < 1500:
        image = image.resize((image.width*2, image.height*2))
    messages = [{'role':'user', 'content':[
        {'type':'image', 'image':image}, {'type':'text', 'text':'Spotting:' if task=='spotting' else 'OCR:'}]}]
    # Bounded image tokens keep Windows ROCm's SDPA fallback within 16GB.
    # Full pages are tiled by the caller; do not increase this silently.
    max_pixels = profile[task]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors='pt',
        processor_kwargs={'images_kwargs':{'size':{'shortest_edge':profile['min_pixels'], 'longest_edge':max_pixels}}})
    # Validate the real CPU tensors before moving them to the GPU. A configured
    # image budget alone is not evidence that the processor respected it.
    grid = inputs.get('image_grid_thw')
    stats = {'source_size':list(image.size), 'memory_mode':memory_mode, 'pixel_budget':max_pixels}
    if grid is not None:
        patches = int(grid.prod(dim=-1).sum().item())
        patch_size = processor.image_processor.patch_size
        stats.update(grid=grid.tolist(), patches=patches, tensor_pixels=patches*patch_size*patch_size)
        if patches*patch_size*patch_size > max_pixels*1.05:
            raise RuntimeError('OCR 입력 텐서가 이미지 메모리 예산을 초과했습니다. GPU에 올리지 않았습니다.')
    model._ocr_input_stats = stats
    inputs = inputs.to(model.device)
    input_length = inputs['input_ids'].shape[-1]
    for limit in ((2048, 4096) if task == 'spotting' else (1024, 2048)):
        extra = {}
        if progress is not None:
            import time
            from transformers import StoppingCriteria, StoppingCriteriaList
            class Heartbeat(StoppingCriteria):
                def __init__(self):self.started=time.monotonic();self.last=0.
                def __call__(self, input_ids, scores, **kwargs):
                    now=time.monotonic()
                    if now-self.last>=2:
                        progress(('글자 위치 검증 중' if task=='spotting' else '원문 읽는 중')+f' · {int(now-self.started)}초')
                        self.last=now
                    return False
            extra['stopping_criteria']=StoppingCriteriaList([Heartbeat()])
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=limit, do_sample=False, max_time=45., **extra)
        tokens = output[0][input_length:]
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos,list) else [eos])
        if len(tokens) and int(tokens[-1]) in eos:
            # Spotting location tokens are data and must not be stripped.
            if task == 'spotting':
                ids = tokens.tolist()
                while ids and ids[-1] in eos:ids.pop()
                return processor.decode(ids, skip_special_tokens=False).strip()
            return processor.decode(tokens, skip_special_tokens=True).strip()
        if len(tokens) < limit:
            raise RuntimeError('PaddleOCR-VL 추론 시간 제한에 도달했습니다. 잘린 결과를 적용하지 않았습니다. 영역을 확인하세요.')
    raise RuntimeError('PaddleOCR-VL 출력 한도에 도달했습니다. 잘린 결과를 적용하지 않았습니다.')
