import io
from pathlib import Path

import launcher


def test_public_html_uses_generic_name_and_launcher_recognizes_it(monkeypatch):
    root = Path(__file__).resolve().parent.parent
    for filename in ('index.html', 'reader.html'):
        html = (root/'static'/filename).read_text(encoding='utf-8')
        assert '만화 번역툴' in html
        assert '초대형소녀 역식툴' not in html
    monkeypatch.setattr(launcher.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO((root/'static/index.html').read_bytes()))
    assert launcher.is_our_server()
