from types import SimpleNamespace
import hashlib
import json
import numpy as np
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
        force=False,inpaint_method=None)
    assert batch.process(args)==0
    progress=json.loads((args.output/'_work/progress.json').read_text(encoding='utf-8'))
    assert set(progress['pages'])=={'000.png','001.png'}
    assert len(list((args.output/'translated').rglob('*.png')))==2
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}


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
