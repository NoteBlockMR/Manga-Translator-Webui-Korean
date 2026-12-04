from types import SimpleNamespace
import hashlib
import json
import numpy as np
import pytest
from PIL import Image

from scripts import translate_folder as batch
from manga_translator import config, storage
from manga_translator.ocr_cleanup import normalize_japanese_ocr
from manga_translator.rendering import compose_region
from manga_translator.text_regions import group_lines, reconcile_balloons


def test_folder_translation_reaches_second_page_after_japanese_ocr(tmp_path, monkeypatch):
    source=tmp_path/'input';source.mkdir()
    for name in ('000.png','001.png'):
        Image.new('RGB',(120,200),'white').save(source/name)
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    monkeypatch.setattr(storage,'DATA',tmp_path/'unused')
    monkeypatch.setattr(batch.translation,'available_models',lambda:{'connected':True,'models':['stub'],'preferred':'stub'})
    monkeypatch.setattr(batch.models,'detect',lambda *a,**k:[{'bbox':[10,10,110,190],'bubble':np.full((180,100),255,np.uint8),'text_direction':'vertical'}])
    monkeypatch.setattr(batch.models,'ocr',lambda image:'小さな小さな街?')
    monkeypatch.setattr(batch.storage,'ocr_crop',lambda *a:Image.new('RGB',(40,80),'white'))
    monkeypatch.setattr(batch.translation,'translate',lambda *a,**k:'아주 작은 마을?')
    monkeypatch.setattr(batch.models,'unload',lambda:None)
    args=SimpleNamespace(source=source,output=tmp_path/'output',model='stub',analyze_only=False,
        glossary=None,size=1024,confidence=.3,no_tiles=False,no_negative_text=False,personality_id='',nsfw_id='',
        style='자연스러운 만화 대사',tone='preserve',context_note='',include_effects=False,explain_effects=False,
        force=False,inpaint_method=None,separate_vertical_lines=False)
    assert batch.process(args)==0
    progress=json.loads((args.output/'_work/progress.json').read_text(encoding='utf-8'))
    assert set(progress['pages'])=={'000.png','001.png'}
    assert len(list((args.output/'translated').rglob('*.png')))==2
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}


def test_cli_duplicate_regions_are_not_retranslated_on_initial_run_or_resume(tmp_path, monkeypatch):
    from PIL import ImageDraw
    source = tmp_path/'input'
    source.mkdir()
    image = Image.new('RGB', (240, 320), 'white')
    ImageDraw.Draw(image).text((80, 120), 'ABC', fill='black')
    image.save(source/'000.png')
    monkeypatch.setattr(storage, 'DATA', tmp_path/'unused')
    monkeypatch.setattr(batch.translation, 'available_models', lambda: {'connected': True, 'models': ['stub'], 'preferred': 'stub'})
    monkeypatch.setattr(batch.models, 'detect', lambda *a, **k: [
        {'bbox': [30, 40, 210, 280], 'bubble': np.full((240, 180), 255, np.uint8)} for _ in range(2)])
    monkeypatch.setattr(batch.models, 'ocr', lambda *a: '明日は晴れです。')
    monkeypatch.setattr(batch.models, 'unload', lambda: None)
    calls = []
    monkeypatch.setattr(batch.translation, 'translate', lambda text, *a, **k: calls.append(text) or '내일은 맑습니다.')
    args = SimpleNamespace(source=source, output=tmp_path/'output', model='stub', analyze_only=False,
        glossary=None, size=1024, confidence=.3, no_tiles=False, no_negative_text=False, personality_id='', nsfw_id='',
        style='자연스러운 만화 대사', tone='preserve', context_note='', include_effects=False, explain_effects=False,
        force=False, inpaint_method=None, separate_vertical_lines=False)
    assert batch.process(args) == 0
    assert calls == ['明日は晴れです。']
    assert batch.process(args) == 0
    assert len(calls) == 1
    metadata = json.loads(next((args.output/'metadata').glob('*.json')).read_text(encoding='utf-8'))
    regions = metadata['regions']
    assert len(regions) == 2 and regions[1]['duplicate_of'] == regions[0]['id']


def test_auto_vertical_translation_uses_source_direction():
    rgb=np.full((260,120,3),255,np.uint8)
    bubble=np.full((260,120),255,np.uint8)
    ink=np.zeros((260,120),np.uint8)
    vertical,_=compose_region(rgb,bubble,ink,'가나다라마바',max_font=24,writing_mode='auto',text_direction='vertical')
    horizontal,_=compose_region(rgb,bubble,ink,'가나다라마바',max_font=24,writing_mode='horizontal')
    ys,xs=np.nonzero(np.any(vertical<180,axis=2))
    assert np.ptp(ys)>np.ptp(xs)*4
    assert not np.array_equal(vertical,horizontal)


def test_adjacent_balloon_separator_prevents_text_merge():
    rgb=np.full((180,100,3),255,np.uint8)
    lines=[{'bbox':[15,10,35,100],'confidence':.9},{'bbox':[40,10,60,100],'confidence':.9}]
    assert len(group_lines(lines,rgb))==1
    rgb[:,37:40]=0
    blocks=group_lines(lines,rgb)
    assert len(blocks)==2
    balloon={'bbox':[0,0,100,180],'bubble':np.full((180,100),255,np.uint8),'confidence':.9,'refined':False}
    regions=reconcile_balloons([balloon],blocks,rgb)
    assert len(regions)==2
    assert all(r['bbox']!=balloon['bbox'] for r in regions)


def test_repeated_adjective_ocr_repair_does_not_rename_standalone_names():
    assert normalize_japanese_ocr('...小さな小さみ街?')=='...小さな小さな街?'
    assert normalize_japanese_ocr('小さみという街')=='小さみという街'


def test_unanchored_low_confidence_texture_is_not_a_text_region():
    rgb=np.full((180,100,3),255,np.uint8)
    block={'bbox':[15,10,35,100],'confidence':.7,'text_direction':'vertical'}
    assert reconcile_balloons([],[block],rgb)==[]


def test_punctuation_does_not_translate_reference_dialogue(monkeypatch):
    from manga_translator import translation
    monkeypatch.setattr(translation,'request_translation',lambda *a,**k:(_ for _ in ()).throw(AssertionError('must not call model')))
    assert translation.translate('...','stub',context='長い別の台詞')=='...'


def test_vertical_columns_can_be_read_left_to_right(monkeypatch):
    from PIL import ImageDraw
    calls=[];actual=ImageDraw.ImageDraw.text
    def record(self,xy,text,*args,**kwargs):
        calls.append((xy,text));return actual(self,xy,text,*args,**kwargs)
    monkeypatch.setattr(ImageDraw.ImageDraw,'text',record)
    rgb=np.full((200,180,3),255,np.uint8);mask=np.full((200,180),255,np.uint8);ink=np.zeros((200,180),np.uint8)
    compose_region(rgb,mask,ink,'가\n나',writing_mode='vertical',max_font=24)
    assert calls[0][0][0]<calls[1][0][0]
    calls.clear()
    compose_region(rgb,mask,ink,'가\n나',writing_mode='vertical_rl',max_font=24)
    assert calls[0][0][0]>calls[1][0][0]


def test_colored_multiline_caption_is_detected_and_normalized(tmp_path,monkeypatch):
    from PIL import ImageDraw,ImageFont
    from manga_translator.color_text import detect_color_text
    from manga_translator.config import font_path
    from manga_translator.geometry import safe_mask
    image=Image.new('RGB',(480,180),'#101039');draw=ImageDraw.Draw(image)
    font=ImageFont.truetype(font_path(),24)
    for y in (25,65,105):draw.text((25,y),'ABC DEF GHI JKL',font=font,fill='#ff0000',stroke_width=2,stroke_fill='black')
    regions=detect_color_text(np.array(image));assert len(regions)==1
    assert len(regions[0]['color_text_lines'])==3
    monkeypatch.setattr(storage,'DATA',tmp_path)
    state=storage.create(image,'color.png');region=storage.add_region(state,**regions[0])
    groups=storage.ocr_crop_groups(state,region);assert len(groups)==3
    crops=storage.ocr_crops(state,region);assert len(crops)>=3
    for crop in crops:
        colors=np.array(crop)
        assert np.any(colors==0) and np.any(colors==255)
        assert np.all(colors[:,:,0]==colors[:,:,1])
    ink=storage.mask(state,region,'ink');mask=storage.mask(state,region)
    assert not np.any(ink[safe_mask(mask,region['margin'])==0])


@pytest.mark.parametrize('background',[0,255])
def test_independent_vertical_lines_on_left_and_right_stay_separate(background):
    rgb=np.full((180,110,3),background,np.uint8)
    lines=[{'bbox':[20,20,40,140],'confidence':.95},{'bbox':[50,20,70,140],'confidence':.95}]
    balloon={'bbox':[0,0,110,180],'bubble':np.full((180,110),255,np.uint8)}
    blocks=group_lines(lines,rgb,[balloon])
    assert len(blocks)==2
    regions=reconcile_balloons([balloon],blocks,rgb)
    assert len(regions)==2
    assert {tuple(r['text_bbox']) for r in regions}=={tuple(line['bbox']) for line in lines}


def test_close_vertical_lines_in_different_balloons_stay_separate():
    rgb=np.full((180,100,3),255,np.uint8)
    lines=[{'bbox':[20,20,40,140],'confidence':.95},{'bbox':[44,20,64,140],'confidence':.95}]
    balloons=[{'bbox':[10,10,42,160],'bubble':np.full((150,32),255,np.uint8)},
              {'bbox':[43,10,80,160],'bubble':np.full((150,37),255,np.uint8)}]
    assert len(group_lines(lines,rgb,balloons))==2
    common={'bbox':[0,0,100,180],'bubble':np.full((180,100),255,np.uint8)}
    assert len(group_lines(lines,rgb,[common]))==1


def test_vertical_lines_with_shifted_starts_are_separate():
    rgb=np.full((200,100,3),255,np.uint8)
    lines=[{'bbox':[20,60,40,160],'confidence':.95},{'bbox':[44,20,64,120],'confidence':.95}]
    assert len(group_lines(lines,rgb))==2


def test_force_vertical_line_separation_does_not_split_horizontal_paragraphs():
    rgb=np.full((200,200,3),255,np.uint8)
    vertical=[{'bbox':[20,20,40,140],'confidence':.95},{'bbox':[44,20,64,140],'confidence':.95}]
    horizontal=[{'bbox':[20,20,140,40],'confidence':.95},{'bbox':[20,45,140,65],'confidence':.95}]
    assert len(group_lines(vertical,rgb,separate_vertical_lines=True))==2
    assert len(group_lines(horizontal,rgb,separate_vertical_lines=True))==1


def test_left_and_right_vertical_regions_are_translated_individually(tmp_path,monkeypatch):
    from manga_translator import pipeline
    monkeypatch.setattr(storage,'DATA',tmp_path)
    monkeypatch.setattr(pipeline.models,'unload',lambda:None)
    inputs=[]
    def translate(text,*args,**kwargs):
        inputs.append(text);return '왼쪽 문장' if text=='左の文章' else '오른쪽 문장'
    monkeypatch.setattr(pipeline.translation,'translate',translate)
    image=Image.new('RGB',(110,180),'white');rgb=np.array(image)
    lines=[{'bbox':[20,20,40,140],'confidence':.95},{'bbox':[50,20,70,140],'confidence':.95}]
    regions=reconcile_balloons([],group_lines(lines,rgb),rgb)
    state=storage.create(image,'separate.png')
    for item,text in zip(regions,['左の文章','右の文章']):
        storage.add_region(state,**item)['source']=text
    storage.save(state)
    request=SimpleNamespace(action='translate',exclude_effects=True,font_id='',model='stub',
        region_ids=None,context_note='',only_missing=False,glossary='',style='만화 대사',tone='preserve')
    result=pipeline.process_page(state['id'],request,lambda *args:None)
    assert inputs==['左の文章','右の文章']
    assert [r['translation'] for r in result['regions']]==['왼쪽 문장','오른쪽 문장']


@pytest.mark.parametrize('negative',[False,True])
def test_detector_box_containing_both_vertical_columns_is_split(negative):
    from PIL import ImageDraw,ImageFont
    from manga_translator.config import font_path
    image=Image.new('RGB',(180,200),'white');draw=ImageDraw.Draw(image)
    font=ImageFont.truetype(font_path(),22)
    for x in (25,115):
        for row,char in enumerate('가나다라'):draw.text((x,25+row*30),char,font=font,fill='black')
    rgb=np.array(image)
    if negative:rgb=255-rgb
    # Its width makes this merged box look horizontal to the old aspect-ratio test.
    fused=[{'bbox':[15,15,155,170],'confidence':.95}]
    assert len(group_lines(fused,rgb,separate_vertical_lines=True))==2
    assert len(group_lines(fused,rgb))==2


def test_separated_vertical_masks_never_overlap_after_padding():
    rgb=np.full((180,100,3),255,np.uint8)
    lines=[{'bbox':[20,20,40,140],'confidence':.95},{'bbox':[44,20,64,140],'confidence':.95}]
    blocks=group_lines(lines,rgb,separate_vertical_lines=True)
    common={'bbox':[0,0,100,180],'bubble':np.full((180,100),255,np.uint8)}
    regions=reconcile_balloons([common],blocks,rgb)
    assert len(regions)==2
    masks=[]
    for region in regions:
        mask=np.zeros((180,100),bool);x,y,r,b=region['bbox'];mask[y:b,x:r]=region['bubble']>0;masks.append(mask)
    assert not np.any(masks[0]&masks[1])


@pytest.mark.parametrize('negative',[False,True])
def test_sparse_page_recovers_short_column_missing_from_model(negative):
    from PIL import ImageDraw,ImageFont
    from manga_translator.config import font_path
    image=Image.new('RGB',(600,260),'white');draw=ImageDraw.Draw(image);font=ImageFont.truetype(font_path(),22)
    for x,text in [(25,'가나다라마바'),(550,'나다라')]:
        for row,char in enumerate(text):draw.text((x,25+row*32),char,font=font,fill='black')
    rgb=np.array(image)
    if negative:rgb=255-rgb
    left_only=[{'bbox':[20,20,60,230],'confidence':.95}]
    blocks=group_lines(left_only,rgb)
    assert len(blocks)==2
    assert len([b for b in blocks if b['detection_source']=='sparse_text'])==1
    assert len(reconcile_balloons([],blocks,rgb))==2


def test_ocr_padding_cannot_reintroduce_neighbor_column(tmp_path,monkeypatch):
    from PIL import ImageDraw
    monkeypatch.setattr(storage,'DATA',tmp_path)
    image=Image.new('RGB',(110,180),'white');draw=ImageDraw.Draw(image)
    draw.rectangle((21,40,39,55),fill='black')
    draw.rectangle((44,30,54,130),fill='black')
    state=storage.create(image,'ocr_isolation.png')
    region=storage.add_region(state,[0,0,110,180],np.full((180,110),255,np.uint8),text_bbox=[20,35,40,60])
    crop=np.array(storage.ocr_crop(state,region))
    assert np.any(crop==0)
    assert np.all(crop[:,-2:]==255)


def test_cli_forced_reanalysis_keeps_locked_edits_and_session(tmp_path, monkeypatch):
    source=tmp_path/'input';source.mkdir()
    image=Image.new('RGB',(240,320),'white')
    from PIL import ImageDraw
    ImageDraw.Draw(image).text((80,120),'ABC',fill='black');image.save(source/'000.png')
    monkeypatch.setattr(storage,'DATA',tmp_path/'unused')
    monkeypatch.setattr(batch.translation,'available_models',lambda:{'connected':True,'models':['stub'],'preferred':'stub'})
    monkeypatch.setattr(batch.models,'detect',lambda *a,**k:[{'bbox':[30,40,210,280],'bubble':np.full((240,180),255,np.uint8)}])
    calls=[]
    monkeypatch.setattr(batch.models,'ocr',lambda *a:calls.append(True) or '明日は晴れです。')
    monkeypatch.setattr(batch.models,'unload',lambda:None)
    monkeypatch.setattr(batch.translation,'translate',lambda *a,**k:'보관할 번역')
    args=SimpleNamespace(source=source,output=tmp_path/'output',model='stub',analyze_only=False,glossary=None,size=1024,confidence=.3,
        no_tiles=False,no_negative_text=False,personality_id='',nsfw_id='',style='',tone='preserve',context_note='',include_effects=False,
        explain_effects=False,force=False,inpaint_method=None,separate_vertical_lines=False)
    assert batch.process(args)==0
    manifest=args.output/'_work/progress.json';sid=json.loads(manifest.read_text(encoding='utf-8'))['pages']['000.png']['session_id']
    project=args.output/'_work/projects'/sid/'project.json';saved=json.loads(project.read_text(encoding='utf-8'))
    rid=saved['regions'][0]['id'];saved['regions'][0].update(locked=True,locked_exclusion='',locked_page_font='')
    project.write_text(json.dumps(saved,ensure_ascii=False),encoding='utf-8')
    args.force=True
    assert batch.process(args)==0
    after=json.loads(project.read_text(encoding='utf-8'))
    assert len(after['regions'])==1 and after['regions'][0]['id']==rid
    assert after['regions'][0]['translation']=='보관할 번역' and len(calls)==1
    assert json.loads(manifest.read_text(encoding='utf-8'))['pages']['000.png']['session_id']==sid
