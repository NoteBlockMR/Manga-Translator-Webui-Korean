"""Verify the isolated ROCm runtime and image-model GPU operations."""

import json
import sys
import faulthandler
import argparse
from pathlib import Path
from importlib.metadata import version

faulthandler.enable()
faulthandler.dump_traceback_later(60, repeat=True)
print('Loading PyTorch...', flush=True)
import torch
import torch.nn.functional as F
import torchvision
from torchvision.ops import nms
print('PyTorch and torchvision loaded.', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Optional AMD ROCm GPU operation check')
    parser.add_argument('--target', default='')
    args = parser.parse_args()
    target = args.target
    runtime = Path(__file__).resolve().parent.parent / 'runtime.json'
    if not target and runtime.is_file():
        target = json.loads(runtime.read_text(encoding='utf-8')).get('gpu_target', '')
    if sys.prefix == sys.base_prefix:
        raise RuntimeError('Run this script with .venv/Scripts/python.exe.')
    if version('rocm') != '10.1.0' or '+rocm10.1.0' not in torch.__version__:
        raise RuntimeError('Expected ROCm 10.1.0 and its matching PyTorch build.')
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('ROCm GPU is unavailable. Check the AMD driver and wheels.')

    device = torch.device('cuda:0')  # PyTorch also uses the cuda API for ROCm.
    props = torch.cuda.get_device_properties(device)
    print(f'GPU: {props.name} / {props.gcnArchName}', flush=True)
    if target and props.gcnArchName.split(':')[0] != target:
        raise RuntimeError(f'Expected AMD target {target}, got {props.gcnArchName}.')

    with torch.inference_mode():
        x = torch.arange(1024, dtype=torch.float32).reshape(1, 1, 32, 32) / 1024
        kernel = torch.ones(1, 1, 3, 3)
        reference = F.conv2d(x, kernel, padding=1)
        print('Testing FP32 GPU convolution...', flush=True)
        actual = F.conv2d(x.to(device), kernel.to(device), padding=1)
        torch.testing.assert_close(actual.cpu(), reference, rtol=1e-3, atol=1e-4)

        print('Testing FP16 GPU convolution...', flush=True)
        half = F.conv2d(x.to(device, torch.float16), kernel.to(device, torch.float16), padding=1)
        torch.testing.assert_close(half.float().cpu(), reference, rtol=2e-3, atol=1e-3)

        print('Testing torchvision GPU NMS...', flush=True)
        boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9], [20, 20, 30, 30]],
                             dtype=torch.float32, device=device)
        scores = torch.tensor([0.9, 0.8, 0.7], device=device)
        if nms(boxes, scores, 0.5).cpu().tolist() != [0, 2]:
            raise RuntimeError('torchvision GPU NMS returned an unexpected result.')
        torch.cuda.synchronize()

    faulthandler.cancel_dump_traceback_later()
    print(json.dumps({
        'python': sys.version.split()[0],
        'executable': sys.executable,
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'rocm': version('rocm'),
        'hip': torch.version.hip,
        'gpu': props.name,
        'architecture': props.gcnArchName,
        'vram_gib': round(props.total_memory / 1024 ** 3, 2),
        'checks': ['FP32 convolution vs CPU', 'FP16 convolution vs CPU', 'GPU NMS'],
        'status': 'PASS',
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
