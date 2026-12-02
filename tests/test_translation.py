import httpx
import pytest

from manga_translator import translation


def stub_client(monkeypatch, content):
    actual_client = httpx.Client
    def factory(**kwargs):
        kwargs['transport'] = httpx.MockTransport(lambda request: httpx.Response(200, json=content))
        return actual_client(**kwargs)
    monkeypatch.setattr(translation.httpx, 'Client', factory)


def test_ollama_returns_only_content_and_strips_thinking(monkeypatch):
    stub_client(monkeypatch, {'message': {'content': '<think>reason</think>안녕하세요.'}})
    assert translation.translate('こんにちは。', 'local-model') == '안녕하세요.'


@pytest.mark.parametrize('response', [
    {'message': {'content': ''}},
    {'message': {'content': 'unfinished'}, 'done_reason': 'length'},
])
def test_empty_or_truncated_output_is_not_silently_saved(monkeypatch, response):
    stub_client(monkeypatch, response)
    with pytest.raises(RuntimeError):
        translation.translate('こんにちは。', 'local-model')
