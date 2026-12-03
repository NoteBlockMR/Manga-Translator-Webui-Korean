import httpx
import json
import pytest

from manga_translator import translation


def stub_client(monkeypatch, content):
    content = {'done': True, **content}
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


@pytest.mark.parametrize('text', ['文。\n'*350, '文字'*1300, ('一つ目！二つ目？三つ目、続きです。\n')*100])
def test_long_source_split_never_drops_or_repeats_characters(text):
    chunks = translation.split_translation_text(text)
    assert ''.join(chunks) == text
    assert all(0 < len(chunk) <= 500 for chunk in chunks)


def streaming_client(monkeypatch, handler):
    actual_client = httpx.Client
    requests = []
    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(200, json=handler(payload, len(requests)))
    def factory(**kwargs):
        return actual_client(**kwargs, transport=httpx.MockTransport(respond))
    monkeypatch.setattr(translation.httpx, 'Client', factory)
    return requests


def test_long_translation_is_requested_in_order_and_keeps_previous_segment_context(monkeypatch):
    source = ''.join(f'第{i}の文章です。町を歩きながら友達と話します。' for i in range(70))
    chunks = translation.split_translation_text(source)
    requests = streaming_client(monkeypatch, lambda payload, n: {'message': {'content': f'구간{n} 번역.'}, 'done': True, 'done_reason': 'stop'})
    result = translation.translate(source, 'hy-mt2', glossary='町 → 마을')
    assert len(requests) == len(chunks) > 1
    for request, chunk in zip(requests, chunks):
        assert request['messages'][0]['content'].endswith('<TARGET_TEXT>\n'+chunk+'\n</TARGET_TEXT>')
        assert '町 → 마을' in request['messages'][0]['content']
        assert request['options']['num_predict'] == 2048
    assert 'Previous translated segment' in requests[1]['messages'][0]['content']
    assert result == ' '.join(f'구간{n} 번역.' for n in range(1, len(chunks)+1))


def test_length_limited_response_is_discarded_and_retried_as_smaller_segments(monkeypatch):
    source = '今日はみんなで町を歩きます。'*15
    requests = streaming_client(monkeypatch, lambda payload, n: {
        'message': {'content': '잘린 응답' if n == 1 else f'완료{n}.'},
        'done': True, 'done_reason': 'length' if n == 1 else 'stop'})
    result = translation.translate(source, 'hy-mt2')
    assert len(requests) > 2
    assert '잘린 응답' not in result
    assert result.startswith('완료2.')
    assert len(requests) == 1+len(translation.split_translation_text(source, len(source)//2))


def test_repeated_length_failure_stops_instead_of_retrying_forever(monkeypatch):
    requests = streaming_client(monkeypatch, lambda *args: {'message': {'content': '잘림'}, 'done_reason': 'length'})
    with pytest.raises(translation.TranslationLengthError):
        translation.translate('長い文章です。'*30, 'hy-mt2')
    assert len(requests) < 8


def test_cancellation_stops_before_next_long_translation_segment(monkeypatch):
    calls = []
    monkeypatch.setattr(translation, 'request_translation', lambda *args: calls.append(args[0]) or '완료.')
    class Token:
        checks = 0
        def check(self):
            self.checks += 1
            if self.checks == 2:
                raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        translation.translate('長い文章です。'*160, 'hy-mt2', cancel_token=Token())
    assert len(calls) == 1


def test_stream_that_ends_without_done_does_not_return_partial_translation(monkeypatch):
    streaming_client(monkeypatch, lambda *a: {'message': {'content': '잘리기 전 일부 내용'}})
    with pytest.raises(RuntimeError, match='완료 신호'):
        translation.translate('明日は晴れです。', 'hy-mt2')


def test_unclosed_thinking_is_not_saved_as_korean_translation(monkeypatch):
    streaming_client(monkeypatch, lambda *a: {'done': True, 'message': {'content': '<think>reasoning only'}})
    with pytest.raises(RuntimeError, match='생각 과정'):
        translation.translate('明日は晴れです。', 'hy-mt2')
