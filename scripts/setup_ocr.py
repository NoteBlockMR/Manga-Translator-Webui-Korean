"""Download and verify the pinned official PP-OCRv6 recognition model."""
import argparse
import json
import os
import subprocess
import sys
import venv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manga_translator.ppocr_v6 import Recognizer, REPO, REVISION
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true', help='Prepare the separate Transformers GPU runtime too')
    args = parser.parse_args()
    print(f'Downloading / checking {REPO} at {REVISION}', flush=True)
    model = Recognizer()
    result = model(Image.new('RGB', (320, 48), 'white'))
    if result.strip():
        raise RuntimeError('The blank-image check produced unexpected text.')
    print('PP-OCRv6 medium: CPU inference verified. ROCm torch was not replaced.', flush=True)
    if not args.gpu:
        return
    root = Path(__file__).resolve().parent.parent
    main_python = root/'.venv'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if Path(sys.executable).resolve() != main_python.resolve():
        raise RuntimeError('Run this installer with the main .venv Python or setup-ocr.bat.')
    environment = root/'.venv-ocr'
    python = environment/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(environment)
    # Child environment packages take priority. Only unchanged ROCm torch and
    # other compatible packages are read from the existing environment.
    import sysconfig
    main_site = Path(sysconfig.get_path('purelib')).resolve()
    code = 'import sysconfig; print(sysconfig.get_path("purelib"))'
    child_site = Path(subprocess.check_output([str(python), '-c', code], text=True, encoding='utf-8').strip())
    (child_site/'manga_rocm_shared.pth').write_text(str(main_site)+'\n', encoding='utf-8')
    subprocess.run([str(python), '-m', 'pip', 'install', '-r', str(root/'requirements-ocr-gpu.txt'),
                    '-c', str(root/'constraints.txt')], check=True)
    from manga_translator.ppocr_gpu import Recognizer as GPURecognizer
    gpu = GPURecognizer()
    try:
        result = gpu(Image.new('RGB', (320, 48), 'white'))
        if result.strip():
            raise RuntimeError('The GPU blank-image check produced unexpected text.')
        print('GPU inference verified: '+json.dumps(gpu.runtime, ensure_ascii=True), flush=True)
    finally:
        gpu.close()


if __name__ == '__main__':
    main()
