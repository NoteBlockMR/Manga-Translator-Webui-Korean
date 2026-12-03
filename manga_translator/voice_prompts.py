"""Bundled voice metadata imported from the user's LMRPGTranslator project."""
import json
from pathlib import Path

DATA = json.loads(Path(__file__).with_name('voice_presets.json').read_text(encoding='utf-8'))
PRESETS = {
    kind: [{'id': f'{kind}_{index+1}', **row} for index, row in enumerate(DATA[kind])]
    for kind in ('personality', 'nsfw')
}


def selected(kind, identifier):
    if identifier in ('', 'none'):
        return {}
    row = next((row for row in PRESETS[kind] if row['id'] == identifier), None)
    if row is None:
        raise ValueError('알 수 없는 성향 프리셋입니다. 목록을 다시 불러오세요.')
    return row


def instructions(personality_id='', nsfw_id=''):
    personality = selected('personality', personality_id)
    nsfw = selected('nsfw', nsfw_id)
    if not personality and not nsfw:
        return '', ''
    rules = DATA['rules']
    prompt = rules['CHARACTER_PROFILE_RULE']
    if personality:
        prompt += rules['CHARACTER_VOICE_RULE'] + rules['NATURAL_VOICE_RULE']
        prompt += '\n[CHARACTER PERSONALITY]\n' + personality['prompt']
        level = personality.get('profanity', 'source')
        prompt += '\n[THIS SPEAKER\'S PROFANITY STYLE]\n' + DATA['profanity_rules'].get(level, DATA['profanity_rules']['source'])
    if nsfw:
        prompt += rules['NSFW_VOICE_RULE'] + '\n[INTIMATE VOICE]\n' + nsfw['prompt']
    return prompt + '\n', personality.get('speech_register', 'source')


def catalog():
    return {kind: [{key: row.get(key, '') for key in ('id', 'label', 'prompt', 'speech_register')}
                   for row in rows] for kind, rows in PRESETS.items()}
