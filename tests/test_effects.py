import numpy as np
import pytest
from PIL import Image

from manga_translator import storage
from manga_translator.effects import effect_candidate, is_excluded


@pytest.mark.parametrize('text', ['ドン!!', 'ゴゴゴゴ', 'ドドド', 'ガチャ', 'ドキドキ', 'ざわざわ', 'ＢＡＮＧ'])
def test_standalone_sound_words_are_candidates(text):
    assert effect_candidate(text)


@pytest.mark.parametrize('text', ['こんにちは。', 'ドンドン行こう！', 'ゴードン', 'ドキドキしてる', 'バンド', 'はい'])
def test_normal_dialogue_and_names_are_not_rejected_as_katakana(text):
    assert not effect_candidate(text)


def test_manual_dialogue_override_and_global_switch():
    region = {'source': 'ドキドキ', 'text_kind': 'auto'}
    assert is_excluded({}, region)
    region['text_kind'] = 'dialogue'
    assert not is_excluded({}, region)
    region['text_kind'] = 'effect'
    assert is_excluded({}, region)
    assert not is_excluded({'exclude_effects': False}, region)


def test_excluded_effect_preserves_source_pixels_and_saved_translation(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'DATA', tmp_path)
    image = Image.new('RGB', (120, 120), (230, 210, 190))
    state = storage.create(image, 'effect.png')
    bubble = np.full((80, 80), 255, dtype=np.uint8)
    region = storage.add_region(state, [20, 20, 100, 100], bubble)
    region.update(source='ドン！', translation='이전 번역문', text_kind='effect')
    storage.render(state)
    with Image.open(storage.output_path(state)) as rendered:
        assert np.array_equal(np.array(rendered), np.array(image))
    assert region['translation'] == '이전 번역문'
