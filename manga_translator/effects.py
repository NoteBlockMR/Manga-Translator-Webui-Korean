"""Conservative standalone SFX candidates plus explicit user classification."""
import re
import unicodedata

# Only complete standalone sound words are candidates. Do not classify all
# katakana as effects: character names and ordinary dialogue use it as well.
UNITS = (
    'ドン', 'ドド', 'ゴゴ', 'ズドン', 'バン', 'ガン', 'カン', 'ガチャ', 'ガシャン',
    'パタン', 'バタン', 'ガタン', 'ガタ', 'カタ', 'カチ', 'パチ', 'ピッ', 'ビッ',
    'ドキ', 'ワク', 'ザワ', 'サラ', 'シュ', 'ヒュ', 'バサ', 'キラ', 'ピカ', 'ギュ',
    'ズン', 'ゴクリ', 'ゴク', 'モゾ', 'ジロ', 'チラ', 'ムク', 'ガク', 'ブル', 'ビク',
    'ゾク', 'グラ', 'メキ', 'ミシ', 'パキ', 'ペコ', 'ニコ', 'ジー', 'ブン',
)
JAPANESE_EFFECT = re.compile(r'(?:(?:' + '|'.join(re.escape(unit) for unit in sorted(UNITS, key=len, reverse=True)) + r')[ッー~〜]*){1,8}')
ENGLISH_EFFECT = re.compile(r'(?:BANG|BOOM|CRASH|THUD|CLANG|CLICK|WHOOSH|SPLASH|RUMBLE|SFX)', re.I)
REPEATED_EFFECT = re.compile(r'(?:ゴ{3,}|ド{3,}|ザ{3,}|バ{3,})[ッー~〜]*')


def effect_candidate(text):
    text = unicodedata.normalize('NFKC', text or '')
    text = re.sub(r'[\s「」『』【】()。、,.!！?？…・:：;；]', '', text)
    text = ''.join(chr(ord(char)+0x60) if '\u3041' <= char <= '\u3096' else char for char in text)
    return bool(text and (JAPANESE_EFFECT.fullmatch(text) or ENGLISH_EFFECT.fullmatch(text) or REPEATED_EFFECT.fullmatch(text)))


def exclusion_reason(state, region):
    if region.get('duplicate_of'):
        return '같은 글자 마스크가 겹치는 자동 감지 영역입니다. 중복 번역·출력에서 제외하며 기존 편집 내용은 보관합니다.'
    if region.get('locked') and 'locked_exclusion' in region:
        return region['locked_exclusion']
    if not state.get('exclude_effects', True):
        return ''
    kind = region.get('text_kind', 'auto')
    if kind == 'dialogue':
        return ''
    if kind == 'effect':
        return '효과음으로 지정되어 원본을 유지합니다.'
    if effect_candidate(region.get('source', '')):
        return '효과음 후보로 분류되어 원본을 유지합니다. 대사라면 글자 종류를 대사로 변경하세요.'
    return ''


def is_excluded(state, region):
    return bool(exclusion_reason(state, region))


def is_effect(region):
    return region.get('text_kind') == 'effect' or (region.get('text_kind', 'auto') == 'auto' and effect_candidate(region.get('source', '')))
