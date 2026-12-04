"""Optional, isolated Koharu mask audit; does not modify application projects.

Requires rfdetr==1.7.0, Transformers 5 and safetensors in a separate environment.
Example: python scripts/audit_koharu_layout.py --weights MODEL.safetensors --input page.png
"""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPO = 'mayocream/koharu-layout-highres'
REVISION = '68077eb09401a46e548190ff2786bd405113ea8b'
SHA256 = '03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255'
CLASSES = ['text', 'onomatopoeia', 'bubble', 'panel']
THRESHOLDS = [.25, .30, .50, .40]


def resize_masks_on_cpu(original_postprocess, outputs, target_sizes):
    import torch
    # Keep RF-DETR's box/score processing; expand only accepted masks on CPU.
    cpu = {key:outputs[key].detach().cpu() for key in ('pred_logits', 'pred_boxes')}
    masks = outputs['pred_masks'].detach().cpu()
    sizes = target_sizes.cpu()
    results = original_postprocess(cpu, sizes)
    logits = cpu['pred_logits']
    indexes = logits.sigmoid().flatten(1).topk(original_postprocess.num_select, dim=1).indices // logits.shape[-1]
    for i, result in enumerate(results):
        accepted = torch.tensor([float(score) >= THRESHOLDS[int(label)] if int(label) < 4 else False
                                 for score,label in zip(result['scores'],result['labels'])])
        for key in list(result):
            result[key] = result[key][accepted]
        chosen = indexes[i][accepted]
        h,w = map(int,sizes[i].tolist())
        result['masks'] = torch.cat([
            torch.nn.functional.interpolate(masks[i,j][None,None].float(),size=(h,w),
                mode='bilinear',align_corners=False)>0 for j in chosen
        ],dim=0) if len(chosen) else torch.empty((0,1,h,w),dtype=torch.bool)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--input', type=Path, action='append', default=[])
    parser.add_argument('--fixtures', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'results'/'koharu_audit')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--resolution', type=int, default=1920)
    parser.add_argument('--precision', choices=['float32', 'bfloat16'], default='bfloat16')
    parser.add_argument('--flash-attention', action='store_true', help='Require fused SDPA; never fall back to quadratic math attention.')
    parser.add_argument('--cpu-masks', action='store_true', help='Resize only accepted masks on CPU, avoiding the 160-mask GPU expansion.')
    args = parser.parse_args()
    if not args.input and not args.fixtures:
        parser.error('Provide --input or --fixtures.')
    if args.resolution <= 0 or args.resolution % 24:
        parser.error('Resolution must be a positive multiple of 24.')
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Weight SHA-256 differs from the pinned model card.')
    # Require a new, dedicated output directory so neither originals nor
    # earlier audit results can be overwritten, even with an unfortunate path.
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from rfdetr import RFDETRSeg2XLarge
    from safetensors.torch import load_file
    torch.set_num_threads(6)
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA/ROCm GPU is available.')
        torch.cuda.set_per_process_memory_fraction(min(1., 4*1024**3/torch.cuda.get_device_properties(0).total_memory))
    start = time.perf_counter()
    # RF-DETR 1.7's loader expects pickle checkpoints. Bypass that loader and
    # its backbone download; load verified safetensors strictly instead.
    # PE=160 is the trained 1920px grid, including when testing smaller inputs.
    with patch('rfdetr.inference.load_pretrain_weights', return_value=[]):
        model = RFDETRSeg2XLarge(pretrain_weights=str(args.weights.resolve()),
            resolution=args.resolution, positional_encoding_size=160,
            num_classes=4, num_select=160, device=args.device)
    model.model.model.load_state_dict(load_file(str(args.weights)), strict=True)
    model.model.model.eval()
    model.model.class_names = CLASSES
    if args.cpu_masks:
        original_postprocess = model.model.postprocess
        class CpuMasks(torch.nn.Module):
            def forward(self, outputs, target_sizes):
                return resize_masks_on_cpu(original_postprocess, outputs, target_sizes)
        model.model.postprocess = CpuMasks()
    report = dict(repo=REPO, revision=REVISION, sha256=SHA256,
                  device=args.device, resolution=args.resolution,
                  precision=args.precision if args.device == 'cuda' else 'float32',
                  flash_attention_required=args.flash_attention, allocator_limit_bytes=4*1024**3 if args.device == 'cuda' else None,
                  cpu_masks=args.cpu_masks,
                  load_seconds=time.perf_counter()-start, cases=[])
    def cases():
        for index, path in enumerate(args.input):
            with Image.open(path) as image:
                yield f'{index:03d}_{path.stem}', image.convert('RGB'), str(path.resolve())
        if args.fixtures:
            from scripts.vision_fixture import fixtures
            for name, image, _ in fixtures():
                yield 'fixture_'+name, image, None
    for name, image, source in cases():
        print('START', name, image.size, flush=True)
        started = time.perf_counter()
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        amp = torch.autocast('cuda', dtype=torch.bfloat16) if args.device == 'cuda' and args.precision == 'bfloat16' else contextlib.nullcontext()
        if args.flash_attention:
            from torch.nn.attention import sdpa_kernel, SDPBackend
            attention = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        else:
            attention = contextlib.nullcontext()
        try:
            with torch.inference_mode(), amp, attention:
                detected = model.predict(image, threshold=.25, include_source_image=False)
        except Exception as exc:
            report['failure'] = dict(name=name, seconds=time.perf_counter()-started, error=str(exc))
            if args.device == 'cuda':
                report['failure'].update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                         peak_reserved_bytes=torch.cuda.max_memory_reserved())
            (args.output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            raise
        records = []
        overlay = image.convert('RGBA')
        for index, (box, score, cls) in enumerate(zip(detected.xyxy, detected.confidence, detected.class_id)):
            cls = int(cls)
            if cls < 0 or cls >= len(CLASSES) or score < THRESHOLDS[cls]:
                continue
            mask = detected.mask[index]
            mask_file = f'{name}_{index:03d}_{CLASSES[cls]}.png'
            Image.fromarray(mask).save(args.output/mask_file)
            color = [(255,0,0), (255,0,255), (0,100,255), (0,190,60)][cls]
            layer = Image.new('RGBA', image.size, color+(0,))
            layer.putalpha(Image.fromarray((mask*65).astype(np.uint8)))
            overlay = Image.alpha_composite(overlay, layer)
            records.append(dict(kind=CLASSES[cls], score=float(score), bbox=box.tolist(),
                                mask_pixels=int(mask.sum()), mask=mask_file))
        draw = ImageDraw.Draw(overlay)
        for record in records:
            draw.rectangle(record['bbox'], outline='blue', width=2)
            draw.text(tuple(record['bbox'][:2]), f"{record['kind']} {record['score']:.2f}", fill='red')
        overlay.convert('RGB').save(args.output/f'{name}_overlay.jpg')
        case = dict(name=name, source=source, seconds=time.perf_counter()-started, detections=records)
        if args.device == 'cuda':
            case.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
            torch.cuda.empty_cache()
        report['cases'].append(case)
        (args.output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('DONE', name, f"{case['seconds']:.2f}s", {kind:sum(r['kind']==kind for r in records) for kind in CLASSES}, flush=True)


if __name__ == '__main__':
    main()
