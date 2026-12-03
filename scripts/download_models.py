"""Pre-download pinned balloon, manga text-line and Japanese OCR models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manga_translator import config
from huggingface_hub import hf_hub_download, snapshot_download

print('Downloading speech bubble model...', flush=True)
hf_hub_download(config.BUBBLE_REPO, 'model.pt', revision=config.BUBBLE_REVISION)
print('Downloading manga text-line verification model...', flush=True)
hf_hub_download(config.TEXT_REPO, 'manga-text-detector.pt', revision=config.TEXT_REVISION)
print('Downloading Japanese OCR model...', flush=True)
snapshot_download(config.OCR_REPO, revision=config.OCR_REVISION,
                  allow_patterns=['*.json', '*.txt', '*.bin'])
print('Models cached. Translation uses your existing Ollama installation.', flush=True)
