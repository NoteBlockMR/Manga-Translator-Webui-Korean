"""Interactive AMD/ROCm setup. Run via setup.bat using Python 3.12."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = 'https://stable.repo.amd.com/rocm/whl-next/'
TORCH = '2.13.0+rocm10.1.0'
VISION = '0.28.0+rocm10.1.0'
TARGETS = [
    ('gfx1200', 'Radeon RX 9060 / RX 9060 XT'),
    ('gfx1201', 'Radeon RX 9070 / RX 9070 XT'),
    ('gfx1100', 'Radeon RX 7900 series'),
    ('gfx1101', 'Radeon RX 7700 XT / RX 7800 XT'),
    ('gfx1102', 'Radeon RX 7600 series'),
]


def run(command):
    print('\n> ' + subprocess.list2cmdline([str(part) for part in command]), flush=True)
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True)


def confirm(message, default=False, assume_yes=False):
    if assume_yes:
        return default
    answer = input(message + (' [Y/n]: ' if default else ' [y/N]: ')).strip().lower()
    return default if not answer else answer in ('y', 'yes')


def detect_gpus():
    try:
        result = subprocess.run(['powershell', '-NoProfile', '-Command',
                                 '(Get-CimInstance Win32_VideoController).Name | ConvertTo-Json -Compress'],
                                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=20, check=True)
        names = json.loads(result.stdout.strip())
        return names if isinstance(names, list) else [names]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def suggested_target(names):
    text = ' '.join(names).upper()
    for pattern, target in [
        (r'RX\s*9060', 'gfx1200'), (r'RX\s*9070', 'gfx1201'),
        (r'RX\s*7900', 'gfx1100'), (r'RX\s*(7700|7800)', 'gfx1101'),
        (r'RX\s*7600', 'gfx1102'),
    ]:
        if re.search(pattern, text):
            return target
    return None


def choose_target(args):
    if args.target:
        target = args.target
    else:
        names = detect_gpus()
        for name in names:
            print('Detected GPU: ' + name)
        suggested = suggested_target(names)
        if suggested and confirm(f'Use detected AMD target {suggested}?', default=True, assume_yes=args.yes):
            return suggested
        if args.yes:
            raise RuntimeError('Could not auto-detect a supported target. Pass --target gfxXXXX explicitly.')
        print('\nChoose the AMD GPU target:')
        for number, (identity, label) in enumerate(TARGETS, 1):
            print(f'  {number}. {label} ({identity})')
        print('  6. Enter another AMD gfx target manually')
        choice = input('Selection [1-6, Q to quit]: ').strip().lower()
        if choice == 'q':
            raise KeyboardInterrupt
        if choice in ('1', '2', '3', '4', '5'):
            return TARGETS[int(choice)-1][0]
        if choice != '6':
            raise ValueError('Invalid GPU selection.')
        target = input('AMD target, for example gfx1151: ').strip().lower()
    if not re.fullmatch(r'gfx[0-9a-f]{3,5}', target):
        raise ValueError('Invalid AMD gfx target.')
    return target


def find_ollama():
    executable = shutil.which('ollama')
    if executable:
        return executable
    candidate = Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs/Ollama/ollama.exe'
    return str(candidate) if candidate.is_file() else None


def main():
    parser = argparse.ArgumentParser(description='AMD ROCm setup for Manga Translator')
    parser.add_argument('--target', help='AMD gfx target; for example gfx1200')
    parser.add_argument('--yes', action='store_true', help='Use safe defaults without interactive questions')
    parser.add_argument('--skip-models', action='store_true', help='Download image models on first application use instead')
    parser.add_argument('--ollama-model', help='Optional Ollama model to pull')
    args = parser.parse_args()
    if os.name != 'nt' or sys.version_info[:2] != (3, 12):
        raise RuntimeError('This installer requires 64-bit Python 3.12 on Windows.')
    import struct
    if struct.calcsize('P') != 8:
        raise RuntimeError('Install 64-bit Python, not the 32-bit version.')
    print('Manga Translator - AMD ROCm 10.1 Setup\n')
    print('Install a compatible AMD Radeon driver before using GPU inference.')
    print('GPU mappings select kernel packages; support depends on AMD runtime and driver compatibility.')
    target = choose_target(args)
    environment = ROOT / '.venv'
    python = environment / 'Scripts/python.exe'
    if not python.is_file():
        print('\nCreating an isolated .venv...')
        venv.EnvBuilder(with_pip=True).create(environment)
    else:
        run([python, '-c', 'import sys; assert sys.version_info[:2] == (3, 12), "Existing .venv must use Python 3.12"'])
    run([python, '-m', 'pip', 'install', '--upgrade', 'pip', '--index-url', 'https://pypi.org/simple'])
    run([python, '-m', 'pip', 'install', '--index-url', INDEX,
         f'torch[device-{target}]=={TORCH}', f'torchvision[device-{target}]=={VISION}', 'rocm==10.1.0'])
    run([python, '-m', 'pip', 'install', '--index-url', 'https://pypi.org/simple',
         '-r', ROOT / 'requirements.txt', '-c', ROOT / 'constraints.txt'])
    run([python, '-m', 'pip', 'check'])
    (ROOT / 'runtime.json').write_text(json.dumps({'gpu_target': target, 'torch': TORCH, 'rocm': '10.1.0'}, indent=2), encoding='utf-8')
    if not args.skip_models and confirm('Download speech bubble, text-line and Japanese OCR models now?', default=True, assume_yes=args.yes):
        run([python, ROOT / 'scripts/download_models.py'])
        if confirm('Prepare PP-OCRv6 GPU in a separate environment and verify GPU inference?', default=True, assume_yes=args.yes):
            run([python, ROOT / 'scripts/setup_ocr.py', '--gpu'])
    ollama = find_ollama()
    if ollama is None:
        print('\nOllama was not found. Install and start it from https://ollama.com/download/windows')
        print('Then run setup-ollama.bat to download a translation model.')
    elif args.ollama_model:
        run([ollama, 'pull', args.ollama_model])
    elif confirm('Download the Hy-MT2 7B translation model with Ollama? Start Ollama first.', assume_yes=args.yes):
        run([ollama, 'pull', 'hf.co/tencent/Hy-MT2-7B-GGUF:Q4_K_M'])
    if confirm('Run the optional GPU operation check now?', assume_yes=args.yes):
        run([python, ROOT / 'scripts/verify_gpu.py', '--target', target])
    print('\nSetup finished. Double-click start.bat to open the WebUI.')
    print('The installer does not translate or modify your manga files.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\nSetup cancelled. Run setup.bat again to continue.')
        raise SystemExit(130)
    except Exception as exc:
        print(f'\n[ERROR] {exc}', file=sys.stderr)
        raise SystemExit(1)
