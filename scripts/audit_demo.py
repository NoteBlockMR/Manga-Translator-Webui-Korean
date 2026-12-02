"""Audit a completed demo session without rerunning expensive GPU inference."""
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manga_translator import storage
from manga_translator.geometry import safe_mask


def normalized(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def main(session_id):
    state = storage.load(session_id)
    assert state['output_revision'] == state['revision'], 'Output is stale.'
    assert len(state['regions']) == 3, 'Expected the three generated demo bubbles.'
    expected = ['今日はいい天気ですね。', '一緒に出かけよう!', 'ありがとう。うれしい!']
    assert [normalized(r['source']) for r in state['regions']] == list(map(normalized, expected))
    assert all(r['translation'].strip() and not r['warning'] for r in state['regions'])
    original = np.array(storage.original(state))
    output_path = storage.directory(session_id) / 'translated.png'
    output = np.array(Image.open(output_path))
    assert original.shape == output.shape
    allowed = np.zeros(original.shape[:2], dtype=bool)
    for region in state['regions']:
        x1, y1, x2, y2 = region['bbox']
        allowed[y1:y2, x1:x2] |= safe_mask(storage.mask(state, region), region['margin']) > 0
    changed = np.any(original != output, axis=2)
    assert np.count_nonzero(changed) > 0
    assert not np.any(changed & ~allowed), 'Pixels outside the protected interiors changed.'
    result = {
        'session_id': session_id, 'demo_bubbles': 3, 'correct_ocr': 3,
        'translated_bubbles': 3, 'changed_pixels': int(np.count_nonzero(changed)),
        'changed_pixels_outside_protected_interiors': 0,
        'all_boundaries_refined': all(r['refined'] for r in state['regions']),
        'output_sha256': hashlib.sha256(output_path.read_bytes()).hexdigest(), 'status': 'PASS',
        'scope': 'Generated demo only; this does not measure accuracy on real manga.',
    }
    (storage.directory(session_id) / 'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: .venv/Scripts/python.exe scripts/audit_demo.py SESSION_ID')
    main(sys.argv[1])
