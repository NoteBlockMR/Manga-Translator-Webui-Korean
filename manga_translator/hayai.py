"""Pinned crop OCR, loaded only in the isolated Transformers 5 worker."""
REPO = 'JustANormalTinkerer/hayai-ocr-v2.7-supernova'
REVISION = '90fc61482c33858ee9ea227cd797f6fdff33345c'
VISION_REPO = 'google/siglip2-base-patch16-naflex'
VISION_REVISION = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'


def load():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModel, AutoProcessor, Siglip2VisionConfig
    path = snapshot_download(REPO, revision=REVISION, allow_patterns=['*.json', '*.py', '*.safetensors'])
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    # Supply the small encoder config explicitly: upstream otherwise resolves main.
    config.vision_config = Siglip2VisionConfig.from_pretrained(VISION_REPO, revision=VISION_REVISION).to_dict()
    model = AutoModel.from_pretrained(path, config=config, trust_remote_code=True).to('cuda:0').eval()
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    return model, processor


class CaptureTokenizer:
    def __init__(self, tokenizer):
        self.base = tokenizer
        self.lengths = []

    def __getattr__(self, name):
        if name == 'tokenizer':
            raise AttributeError(name)
        return getattr(self.base, name)

    def decode(self, tokens, **kwargs):
        self.lengths.append(len(tokens))
        return self.base.decode(tokens, **kwargs)


def recognize(model, processor, image):
    import torch
    inputs = processor(images=image.convert('RGB'), max_patches='auto', device='cuda:0', dtype=torch.float32)
    for limit in (1024, 2048):
        tokenizer = CaptureTokenizer(processor.tokenizer)
        with torch.inference_mode():
            text = model.generate(**{k: inputs[k] for k in ('pixel_values', 'pixel_attention_mask', 'spatial_shapes')},
                                  tokenizer=tokenizer, max_new_tokens=limit, use_cuda_graph=False)[0]
        if tokenizer.lengths and max(tokenizer.lengths) < limit:
            return text
    raise RuntimeError('Hayai OCR 출력 한도에 도달했습니다. 잘린 원문을 적용하지 않았습니다. 영역을 나눠 주세요.')
