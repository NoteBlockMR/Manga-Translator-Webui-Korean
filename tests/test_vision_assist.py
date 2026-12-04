import numpy as np
import pytest
from PIL import Image, ImageDraw
from manga_translator import vision_assist as v, hayai
from manga_translator.overlap import merge_detections
from scripts.overlap_fixture import fixture_font


class Memory:
    def __init__(self, *args, **kwargs):pass
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def after_release(self):return {'peak_used_bytes':123}


@pytest.fixture
def isolated(monkeypatch):
    from types import SimpleNamespace
    from manga_translator import paddle_vl
    released=[]
    monkeypatch.setattr(v,'MemoryTrace',Memory)
    backend=SimpleNamespace(model=v.DEFAULT_MODEL,verify=lambda *args:v.Verdict(verdict='uncertain',text=''),
        discover=lambda *args:v.Discoveries(status='ok',regions=[]),close=lambda:released.append(v.DEFAULT_MODEL))
    monkeypatch.setattr(paddle_vl,'SpottingBackend',lambda:backend)
    image=Image.new('RGB',(160,100),'white')
    region=dict(bbox=[0,0,160,100],bubble=np.full((100,160),255,np.uint8))
    return image,region,released,backend


def test_coordinates_and_full_window_coverage():
    assert v.normalized_box([100,200,900,800],(10,20,1010,520))==[110,120,910,420]
    for box in ([0,0,0,100],[-1,0,10,10],[0,0,1001,10],[True,0,20,30]):
        with pytest.raises(ValueError):v.normalized_box(box,(0,0,100,100))
    coverage=np.zeros((2880,2160),bool)
    for x,y,r,b in v.recovery_windows(2160,2880):coverage[y:b,x:r]=True
    assert coverage.all()


def test_only_two_explicit_negatives_remove_candidate(isolated,monkeypatch):
    image,region,released,backend=isolated
    for answers,expected in [(['no_text','no_text'],0),(['no_text','uncertain'],1),(['text'],1)]:
        iterator=iter(answers)
        monkeypatch.setattr(backend,'verify',lambda *args:v.Verdict(verdict=next(iterator),text=''))
        result,report=v.assist(image,[region],recover=False)
        assert len(result)==expected
        assert report['rejected']==1-expected
    assert len(released)==3


def test_network_error_keeps_original_and_marks_review(isolated,monkeypatch):
    image,region,released,backend=isolated
    def fail(*args):raise RuntimeError('offline')
    monkeypatch.setattr(backend,'verify',fail)
    result,report=v.assist(image,[region],recover=False)
    assert result[0]['bbox']==region['bbox']
    assert result[0]['vision_evidence']['verdict']=='uncertain'
    assert report['status']=='partial' and released


def test_new_ink_inside_existing_box_is_preserved_in_union():
    a=np.zeros((40,60),np.uint8);a[10:20,10:25]=255
    b=a.copy();b[25:30,40:50]=255
    region=dict(bbox=[0,0,60,40],bubble=np.full_like(a,255),ink_override=a)
    other=dict(region,ink_override=b,vision_evidence={'recovered':True,'verdict':'text'})
    image=Image.new('RGB',(60,40),'white')
    assert not v.covered_ink(image,other,[region])
    merged=merge_detections([region,other],np.array(image))
    assert len(merged)==1 and np.array_equal(merged[0]['ink_override'],b)
    assert merged[0]['vision_evidence']['recovered']


def test_validation_excludes_nearby_real_text_outside_selected_mask():
    image=Image.new('RGB',(200,130),'white')
    ImageDraw.Draw(image).text((15,15),'明日の朝',font=fixture_font(24),fill='black')
    selected=np.zeros((130,200),np.uint8);selected[90:110,150:180]=255
    region=dict(bbox=[0,0,200,130],bubble=np.full_like(selected,255),ink_override=selected)
    crop=v.verification_crop(image,region)
    assert np.all(np.array(crop)==255)  # Real writing is outside the actual selection.


def test_recovery_keeps_known_colored_glyphs_and_ignores_padding_only_overlap():
    image=Image.new('RGB',(240,90),'#90b9d1')
    ImageDraw.Draw(image).text((15,15),'明日の朝',font=fixture_font(24),fill='#df3c7b',stroke_width=2,stroke_fill='black')
    known=dict(bbox=[0,0,170,75],text_bbox=[10,10,160,70],bubble=np.full((75,170),255,np.uint8),text_color_hint=[223,60,123])
    proposal=v.TextBox(bbox=[42,100,630,700],text='明日の朝',direction='horizontal',kind='narration')
    candidate=v.proposal_candidate(image,proposal,(0,0,240,90),[known])
    assert candidate is not None and candidate['text_color_hint']==known['text_color_hint']
    assert v.covered_ink(image,candidate,[known])


def test_recovery_requires_pixels_and_independent_confirmation(isolated,monkeypatch):
    image,_,released,backend=isolated
    ImageDraw.Draw(image).text((15,20),'明日の朝',font=fixture_font(24),fill='black')
    proposal=v.TextBox(bbox=[80,150,700,700],text='明日の朝',direction='horizontal',kind='narration')
    monkeypatch.setattr(backend,'discover',lambda *args:v.Discoveries(status='ok',regions=[proposal,proposal]))
    monkeypatch.setattr(backend,'verify',lambda *args:v.Verdict(verdict='text',text='明日の朝'))
    result,report=v.assist(image,[])
    assert len(result)==1 and report['recovered']==1 and released
    assert np.count_nonzero(result[0]['ink_override'])>20


def test_hayai_tokenizer_proxy_tracks_tokens_without_unwrapping():
    class Tokenizer:
        bos_token_id=1
        def decode(self,ids,**kwargs):return 'ok'
    proxy=hayai.CaptureTokenizer(Tokenizer())
    assert not hasattr(proxy,'tokenizer')
    assert proxy.bos_token_id==1 and proxy.decode([1,2,3])=='ok' and proxy.lengths==[3]


def test_cancellation_releases_only_the_assistance_model(isolated,monkeypatch):
    image,region,released,backend=isolated
    class Cancelled(Exception):pass
    class Token:
        def check(self):raise Cancelled()
    with pytest.raises(Cancelled):v.assist(image,[region],cancel_token=Token())
    assert released==[v.DEFAULT_MODEL]


def test_hayai_retries_token_limit_and_never_returns_truncated_text():
    class Processor:
        tokenizer=object()
        def __call__(self,**kwargs):return dict(pixel_values=1,pixel_attention_mask=1,spatial_shapes=1)
    class Model:
        def __init__(self):self.calls=[]
        def generate(self,tokenizer,max_new_tokens,**kwargs):
            self.calls.append(max_new_tokens);tokenizer.lengths=[max_new_tokens];return ['partial']
    model=Model()
    with pytest.raises(RuntimeError,match='잘린 원문'):
        hayai.recognize(model,Processor(),Image.new('RGB',(30,30)))
    assert model.calls==[1024,2048]


def test_pipeline_forwards_assist_options_and_preserves_locked_regions(tmp_path,monkeypatch):
    import app
    from manga_translator import storage,config,models,pipeline
    monkeypatch.setattr(storage,'DATA',tmp_path)
    monkeypatch.setattr(config,'DATA',tmp_path)
    image=Image.new('RGB',(200,120),'white')
    ImageDraw.Draw(image).text((15,20),'明日の朝',font=fixture_font(24),fill='black')
    state=storage.create(image,'fixture.png')
    region=storage.add_region(state,[0,0,150,100],np.full((100,150),255,np.uint8))
    region.update(locked=True,source='明日の朝',translation='내일 아침')
    storage.save(state)
    monkeypatch.setattr(models,'detect',lambda *args,**kwargs:[])
    monkeypatch.setattr(models,'unload',lambda:None)
    seen={}
    released=[]
    monkeypatch.setattr(v,'unload',lambda model:released.append(model))
    def assisted(image,regions,**kwargs):
        seen.update(kwargs)
        return [],{'status':'complete','recovered':0}
    monkeypatch.setattr(v,'assist',assisted)
    request=app.JobRequest(action='analyze',model='selected-translator',vision_assist=True,vision_recover=False,vision_context=8192)
    result=pipeline.process_page(state['id'],request,lambda *args:None)
    assert seen['recover'] is False and seen['context']==8192
    assert released==['selected-translator']
    assert result['regions'][0]['id']==region['id'] and result['regions'][0]['translation']=='내일 아침'
    assert storage.load(state['id'])['vision_detection']['status']=='complete'
