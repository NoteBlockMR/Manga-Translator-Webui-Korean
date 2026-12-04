"""Resumeable local folder translation. No inputs are modified."""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manga_translator import config, models, storage, translation, folder_workspace, voice_prompts, pipeline
from manga_translator.geometry import reading_order
from manga_translator.effects import is_excluded, is_effect
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp'}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def natural_key(path):
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r'(\d+)', str(path))]


@contextmanager
def batch_lock(path):
    """OS-held lock is automatically released after a crash or Ctrl+C."""
    with path.open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('같은 결과 폴더를 처리 중인 다른 창이 있습니다.') from exc
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError('같은 결과 폴더를 처리 중인 다른 작업이 있습니다.') from exc
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def open_image(path):
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(path) as image:
            if image.width * image.height > config.MAX_PIXELS:
                raise ValueError('이미지가 4천만 픽셀을 초과합니다.')
            image = ImageOps.exif_transpose(image)
            if image.mode in ('RGBA', 'LA') or 'transparency' in image.info:
                rgba = image.convert('RGBA')
                return Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
            return image.convert('RGB')


def process(args):
    source = args.source.resolve()
    if not source.is_dir():
        raise ValueError(f'만화 폴더가 없습니다: {source}')
    output = args.output.resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('원본과 결과는 서로 포함되지 않는 별도 폴더로 지정하세요.')
    files = sorted((p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
    if not files:
        raise ValueError('PNG, JPG, WEBP 이미지가 없습니다.')
    # Detect colliding output names before writing any results.
    targets = [str(p.relative_to(source).with_suffix('.png')).casefold() for p in files]
    if len(set(targets)) != len(targets):
        raise ValueError('같은 폴더에 이름이 같고 확장자만 다른 이미지가 있습니다. 파일명을 구분해 주세요.')
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / '_work'
    checkpoint.mkdir(exist_ok=True)
    with batch_lock(checkpoint / 'batch.lock'):
        return run(args, source, output, checkpoint, files)


def run(args, source, output, checkpoint, files):
    manifest_path = checkpoint / 'progress.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {'source': str(source), 'pages': {}}
    if manifest['source'] != str(source):
        raise ValueError('이 결과 폴더에는 다른 원본의 작업이 있습니다. 다른 결과 폴더를 지정하세요.')
    status = translation.available_models()
    if not args.analyze_only and not status['connected']:
        raise RuntimeError(status.get('error', 'Ollama를 실행해 주세요.'))
    model = args.model or status.get('preferred', '')
    if not args.analyze_only and (not model or model not in status['models']):
        raise ValueError('설치된 Ollama 모델이 없습니다. --model에 설치된 모델명을 지정하세요.')
    glossary = args.glossary.read_text(encoding='utf-8') if args.glossary else ''
    analysis_key = fingerprint([args.size, args.confidence, not args.no_tiles, config.BUBBLE_REVISION,
                                config.OCR_REVISION, config.TEXT_REVISION, not args.no_negative_text, args.separate_vertical_lines,
                                getattr(args, 'tile_size', 768), getattr(args, 'analysis_profile', 'original'),
                                getattr(args, 'ocr_engine', 'manga_ocr'), 'review-layout-v12'])
    voice_prompts.instructions(args.personality_id, args.nsfw_id)
    translation_key = fingerprint([model, glossary, args.style, args.tone, args.context_note, not args.include_effects,
                                   args.personality_id, args.nsfw_id, voice_prompts.DATA, args.explain_effects, 'reader-colors-v2'])
    render_key = fingerprint(['balanced-visible-center-v2'])
    storage.DATA = checkpoint / 'projects'
    storage.DATA.mkdir(exist_ok=True)
    analyzed, completed, errors, warnings_list = 0, 0, [], []
    previous_context = ''
    print(f'원본: {source}\n결과: {output}\n이미지: {len(files)}개\n모델: {model or "분석만"}', flush=True)
    print('파일명 순서대로 한 페이지의 감지, OCR, 번역, 저장을 마친 후 다음 페이지로 이동합니다.', flush=True)
    for index, path in enumerate(files, 1):
        relative = path.relative_to(source).as_posix()
        phase = 'analysis'
        print(f'\n[{index}/{len(files)}] {relative}', flush=True)
        try:
            with path.open('rb') as stream:
                raw = stream.read(config.MAX_UPLOAD + 1)
            if len(raw) > config.MAX_UPLOAD:
                raise ValueError('이미지는 40MB 이하여야 합니다.')
            digest = hashlib.sha256(raw).hexdigest()
            entry = manifest['pages'].get(relative)
            if not entry or entry.get('sha256') != digest:
                state = storage.create(open_image(io.BytesIO(raw)), path.name)
                entry = {'session_id': state['id'], 'sha256': digest, 'analysis_key': analysis_key,
                         'detected': False, 'analyzed': False, 'translation_key': translation_key}
                manifest['pages'][relative] = entry
                write_json(manifest_path, manifest)
            elif args.force or entry.get('analysis_key') != analysis_key:
                entry.update(analysis_key=analysis_key, detected=False, analyzed=False)
                entry.pop('render_key', None)
                write_json(manifest_path, manifest)
            state = storage.load(entry['session_id'])
            if 'exclude_effects' not in state or state['exclude_effects'] != (not args.include_effects or args.explain_effects):
                state['exclude_effects'] = not args.include_effects or args.explain_effects
                state['revision'] += 1
            state.update(source_path=str(path), source_sha256=digest, folder_root=str(source),
                         source_relative_path=relative)
            folder_workspace.attach(state, raw, workspace=output)
            storage.save(state)
            if not entry['detected']:
                candidates = models.detect(storage.original(state), args.confidence, args.size, not args.no_tiles,
                                           lambda message, percent: print(f'  {message}', flush=True),
                                           negative_text=not args.no_negative_text,
                                           separate_vertical_lines=args.separate_vertical_lines,
                                           tile_size=getattr(args, 'tile_size', 768), analysis_profile=getattr(args, 'analysis_profile', 'original'))
                storage.snapshot_edit(state, label='폴더 말풍선 재분석 · 잠금 유지')
                storage.replace_detected(state, candidates)
                state['analysis_complete'] = True
                state['analysis_options'] = {'separate_vertical_lines': args.separate_vertical_lines}
                state['revision'] += 1
                storage.save(state)
                entry['detected'] = True
                write_json(manifest_path, manifest)
            storage.prune_empty_auto_regions(state)
            storage.refresh_duplicate_flags(state)
            if not entry['analyzed']:
                for number, region in enumerate(state['regions'], 1):
                    if region.get('locked') or region.get('batch_ocr_done') or region.get('duplicate_of'):
                        continue
                    engine = getattr(args, 'ocr_engine', 'manga_ocr')
                    groups = storage.ocr_crop_groups(state, region, engine)
                    source_text = models.read_ocr_groups(groups, engine, getattr(args, 'analysis_profile', 'original'))
                    if not source_text.strip():
                        raise ValueError(f'OCR {number}: 원문을 읽지 못했습니다. 마스크를 확인하거나 다른 OCR 모델로 다시 시도하세요.')
                    storage.set_source(region, source_text)
                    region['ocr_engine'] = engine
                    region['batch_ocr_done'] = True
                    state['revision'] += 1
                    storage.save(state)
                    print(f'  OCR {number}/{len(state["regions"])}: {region["source"]}', flush=True)
                entry['analyzed'] = True
                write_json(manifest_path, manifest)
            analyzed += 1
            if not args.analyze_only:
                phase = 'translation'
                if entry.get('translation_key') != translation_key:
                    storage.snapshot_edit(state, label='번역 모델 변경')
                    for region in state['regions']:
                        if region.get('locked'):
                            continue
                        region['translation'] = ''
                        region['effect_note'] = ''
                    state['revision'] += 1
                    storage.save(state)
                    entry['translation_key'] = translation_key
                    write_json(manifest_path, manifest)
                models.unload()
                for number, region in enumerate(state['regions'], 1):
                    if region.get('locked') or not region['enabled'] or is_excluded(state, region) or not region['source'].strip() or (region['translation'].strip() and not storage.translation_is_stale(region)):
                        continue
                    context = pipeline.region_context(state, region, args.context_note, previous_context, args.separate_vertical_lines)
                    text = translation.translate(region['source'], model, context, glossary, args.style, args.tone,
                        personality_id=region.get('personality_id') or args.personality_id,
                        nsfw_id=region.get('nsfw_id') or args.nsfw_id)
                    storage.bind_translation(region, text)
                    state['revision'] += 1
                    storage.save(state)
                    print(f'  번역 {number}/{len(state["regions"])}: {region["translation"]}', flush=True)
                if args.explain_effects:
                    for region in state['regions']:
                        if not region.get('locked') and region['enabled'] and is_effect(region) and region['source'].strip() and not region.get('effect_note', '').strip():
                            region['effect_note'] = translation.explain_effect(region['source'], model)
                            state['revision'] += 1
                            storage.save(state)
                phase = 'render'
                if args.inpaint_method is not None:
                    changed = [r for r in state['regions'] if not r.get('locked') and r.get('inpaint_method', 'telea') != args.inpaint_method]
                    if changed:
                        storage.snapshot_edit(state, label='글자 지우기 방식 변경')
                        for region in changed:
                            region['inpaint_method'] = args.inpaint_method
                        state['revision'] += 1
                        storage.save(state)
                saved = Path(state.get('saved_output', ''))
                if (entry.get('render_key') != render_key or state['output_revision'] != state['revision'] or not state.get('saved_output') or
                        not saved.is_file() or not saved.is_relative_to(output / 'translated')):
                    storage.render(state, lambda message: print('  '+message, flush=True))
                entry['render_key'] = render_key
                entry['output'] = str(Path(state['saved_output']).relative_to(output))
                completed += 1
                previous_context = '\n'.join(f"{r['source']} => {r['translation']}" for r in state['regions'] if r['enabled'] and not is_excluded(state, r) and not storage.translation_is_stale(r))
                for region in state['regions']:
                    if region['warning']:
                        warnings_list.append({'file': relative, 'region': region['id'], 'warning': region['warning']})
            relative_path = Path(relative)
            metadata = output / 'metadata' / relative_path.parent / f'{relative_path.stem}_{relative_path.suffix.lstrip(".")}.json'
            metadata.parent.mkdir(parents=True, exist_ok=True)
            write_json(metadata, {'source': relative, 'model': model, 'regions': state['regions'],
                                  'session_id': state['id'], 'saved_output': state.get('saved_output'),
                                  'last_backup': state.get('last_backup')})
            entry.pop('error', None)
            write_json(manifest_path, manifest)
        except Exception as exc:
            print(f'  오류: {exc}', flush=True)
            previous_context = ''
            errors.append({'file': relative, 'phase': phase, 'error': str(exc)})
            if relative in manifest['pages']:
                manifest['pages'][relative]['error'] = str(exc)
            write_json(manifest_path, manifest)
        report = {'source': str(source), 'model': model, 'total_pages': len(files), 'processed_pages': index,
                  'analyzed_pages': analyzed, 'rendered_pages': completed, 'analyze_only': args.analyze_only,
                  'errors': errors, 'warnings': warnings_list}
        write_json(output / 'summary.json', report)
    models.unload()
    print(f'\n완료: 분석 {analyzed}/{len(files)}, 결과 {completed}, 오류 {len(errors)}', flush=True)
    print('같은 명령을 다시 실행하면 저장된 지점부터 이어집니다.', flush=True)
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description='하위 폴더를 포함한 만화 일괄 번역')
    parser.add_argument('source', nargs='?', type=Path, default=config.ROOT / 'mangalist')
    parser.add_argument('--output', type=Path, default=config.ROOT / 'results' / 'mangalist')
    parser.add_argument('--model', default='', help='Ollama에 설치된 정확한 모델명. 생략하면 자동 선택')
    parser.add_argument('--size', type=int, choices=[640, 1024, 1536], default=1024)
    parser.add_argument('--confidence', type=float, default=.3)
    parser.add_argument('--no-tiles', action='store_true')
    parser.add_argument('--no-negative-text', action='store_true', help='검은 독백의 흰 글자 보완 감지 사용 안 함')
    parser.add_argument('--separate-vertical-lines', action='store_true', help='감지된 세로 줄을 각각 별도 영역으로 처리')
    parser.add_argument('--analyze-only', action='store_true', help='감지·OCR만 실행')
    parser.add_argument('--glossary', type=Path, help='UTF-8 고정 용어 파일')
    parser.add_argument('--style', default='자연스러운 만화 대사')
    parser.add_argument('--tone', choices=['preserve', 'casual', 'polite'], default='preserve')
    parser.add_argument('--context-note', default='', help='인물 관계나 상황 메모')
    parser.add_argument('--personality-id', default='', help='기본 성격 ID, 예: personality_1')
    parser.add_argument('--nsfw-id', default='', help='기본 NSFW 성향 ID, 예: nsfw_1')
    parser.add_argument('--explain-effects', action='store_true', help='원본 효과음은 유지하고 읽기 화면용 한국어 해설 생성')
    parser.add_argument('--inpaint-method', choices=['auto', 'background', 'telea', 'lama'], default=None, help='글자 지우기 방식 지정, lama는 최초 모델 다운로드')
    parser.add_argument('--tile-size', type=int, choices=[512, 768, 1024, 1280], default=768, help='큰 이미지의 분석 조각 크기')
    parser.add_argument('--analysis-profile', choices=['original', 'jpg_light', 'jpg_small'], default='original', help='분석용 JPG·축소 설정; 출력은 원본 크기 유지')
    parser.add_argument('--ocr-engine', choices=['ppocr_v6_gpu', 'ppocr_v6', 'manga_ocr', 'hayai', 'paddle_vl'], default='ppocr_v6_gpu', help='v6 GPU(ROCm), v6 CPU(ONNX), MangaOCR, Hayai 중 선택')
    parser.add_argument('--include-effects', action='store_true', help='효과음도 번역에 포함')
    parser.add_argument('--force', action='store_true', help='기존 분석·번역 대신 처음부터 처리')
    args = parser.parse_args()
    if not .1 <= args.confidence <= .95:
        parser.error('--confidence는 0.1~0.95 범위여야 합니다.')
    try:
        return process(args)
    except KeyboardInterrupt:
        print('\n중지했습니다. 같은 명령으로 이어서 처리할 수 있습니다.', flush=True)
        return 130
    except Exception as exc:
        print(f'오류: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
