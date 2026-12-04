"""Package only an explicit allowlist of source files; never include user data."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROOT_FILES = [
    'app.py', 'launcher.py', 'README.md', 'THIRD_PARTY_NOTICES.md',
    'requirements.txt', 'requirements-rocm.txt', 'requirements-ocr-gpu.txt', 'constraints.txt', '.gitignore', '.gitattributes',
    'setup-paddle-vl.bat', 'setup.bat', 'setup-ollama.bat', 'setup-ocr.bat', 'start.bat', 'translate-folder.bat', 'build-source.bat',
    'setup-rocm.ps1', 'start.ps1',
]
SOURCE_DIRS = {'manga_translator': {'.py', '.json'}, 'scripts': {'.py'},
               'static': {'.js', '.css', '.html'}, 'tests': {'.py', '.cjs'}}


def main():
    selected = [ROOT / filename for filename in ROOT_FILES]
    selected.append(ROOT / 'examples/demo.png')
    for directory, suffixes in SOURCE_DIRS.items():
        selected.extend(path for path in (ROOT / directory).rglob('*')
                        if path.is_file() and path.suffix.lower() in suffixes and '__pycache__' not in path.parts)
    missing = [str(path.relative_to(ROOT)) for path in selected if not path.is_file()]
    if missing:
        raise FileNotFoundError('Required source files missing: ' + ', '.join(missing))
    selected = sorted(set(selected))
    destination = ROOT / 'dist'
    destination.mkdir(exist_ok=True)
    target = destination / 'Manga-Translator-AMD-source.zip'
    temporary = target.with_suffix('.zip.tmp')
    records = {}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in selected:
            relative = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            records[relative] = hashlib.sha256(data).hexdigest()
            archive.writestr('Manga-Translator-AMD/' + relative, data)
        archive.writestr('Manga-Translator-AMD/SOURCE_MANIFEST.json', json.dumps(records, indent=2))
    temporary.replace(target)
    print(f'Created: {target}')
    print(f'Source files: {len(selected)}; bytes: {target.stat().st_size}')
    print('Excluded: manga, models, virtual environments, outputs, fonts, credentials and runtime settings.')


if __name__ == '__main__':
    main()
