import pytest
from PIL import Image
from manga_translator import paddle_vl,models


def test_spotting_parser_retains_literal_text_and_all_points():
    text='明日の朝<|LOC_100|><|LOC_200|><|LOC_900|><|LOC_190|><|LOC_910|><|LOC_300|><|LOC_110|><|LOC_310|>'
    assert paddle_vl.parse_spots(text)==[dict(text='明日の朝',bbox=[100,190,910,310],polygon=[100,200,900,190,910,300,110,310])]
    assert paddle_vl.parse_spots('')==[]
    for invalid in ('明日の朝',text+'extra',text.replace('LOC_910','LOC_1001')):
        with pytest.raises(ValueError):paddle_vl.parse_spots(invalid)


def test_ocr_dispatch_passes_cancellation_and_unloads_other_worker(monkeypatch):
    from manga_translator import ppocr_gpu
    calls=[]
    class Worker:
        def __init__(self,*args):calls.append(args)
        def __call__(self,image,token):calls.append(token);return '明日の朝'
        def close(self):calls.append('closed')
    monkeypatch.setattr(ppocr_gpu,'Recognizer',Worker)
    monkeypatch.setattr(models,'_paddle_vl',None)
    monkeypatch.setattr(models,'_hayai',Worker())
    monkeypatch.setattr(models,'_ppocr_gpu',None)
    monkeypatch.setattr(models.inpainting,'unload',lambda:None)
    token=object()
    assert models.ocr(Image.new('RGB',(30,30)),engine='paddle_vl',cancel_token=token)=='明日の朝'
    assert ('paddle_vl_worker.py',) in calls and token in calls and 'closed' in calls


def test_spotting_keeps_location_tokens_and_sets_bounded_image_size():
    import torch
    from types import SimpleNamespace
    class Inputs(dict):
        def to(self,device):return self
    class Processor:
        def apply_chat_template(self,messages,**kwargs):
            self.options=kwargs
            return Inputs(input_ids=torch.tensor([[5,6]]))
        def decode(self,tokens,**kwargs):
            assert kwargs['skip_special_tokens'] is False
            assert tokens==[99]
            return '<|LOC_10|>'
    class Model:
        device='cpu';generation_config=SimpleNamespace(eos_token_id=[2,3])
        def generate(self,**kwargs):return torch.tensor([[5,6,99,3]])
    processor=Processor()
    assert paddle_vl.recognize(Model(),processor,Image.new('RGB',(30,30)),'spotting')=='<|LOC_10|>'
    assert processor.options['processor_kwargs']['images_kwargs']['size']['longest_edge']==384*28*28


def test_worker_waits_for_ready_before_writing_a_large_image():
    import io,json,queue
    from types import SimpleNamespace
    from manga_translator.ppocr_gpu import Recognizer
    worker=Recognizer.__new__(Recognizer)
    worker.ready=False;worker.task='spotting';worker.runtime={};worker.responses=queue.Queue()
    class Input(io.StringIO):
        def write(self,value):
            assert worker.ready
            return super().write(value)
    worker.process=SimpleNamespace(stdin=Input())
    worker.responses.put(json.dumps({'ready':True,'runtime':{'device':'cuda:0'}}))
    worker.responses.put(json.dumps({'ok':True,'text':'明日','runtime':{'device':'cuda:0'}}))
    assert worker(Image.new('RGB',(1000,1000)))=='明日'
    assert json.loads(worker.process.stdin.getvalue())['task']=='spotting'


def test_cancellation_during_model_loading_never_writes_to_stdin():
    import io,queue
    from types import SimpleNamespace
    from manga_translator.ppocr_gpu import Recognizer
    worker=Recognizer.__new__(Recognizer)
    worker.ready=False;worker.task='spotting';worker.responses=queue.Queue();worker.runtime={}
    worker.process=SimpleNamespace(stdin=io.StringIO())
    closed=[];worker.close=lambda:closed.append(True)
    class Cancelled(Exception):pass
    class Token:
        def check(self):raise Cancelled()
    with pytest.raises(Cancelled):worker(Image.new('RGB',(30,30)),Token())
    assert closed and worker.process.stdin.getvalue()==''


def test_vl_crop_preserves_faint_pixels_and_respects_manual_erasure(tmp_path,monkeypatch):
    import numpy as np
    from PIL import ImageDraw
    from manga_translator import storage
    from scripts.overlap_fixture import fixture_font
    monkeypatch.setattr(storage,'DATA',tmp_path)
    image=Image.new('RGB',(320,90),(190,215,205))
    ImageDraw.Draw(image).text((15,15),'明日の朝',font=fixture_font(24),fill=(181,204,195))
    state=storage.create(image,'faint.png')
    region=storage.add_region(state,[0,0,320,90],np.full((90,320),255,np.uint8),text_bbox=[10,10,150,60])
    crop=storage.ocr_crop_groups(state,region,'paddle_vl')[0][0]
    assert np.any(np.all(np.array(crop)==[181,204,195],axis=2))
    Image.new('L',(320,90),0).save(storage.mask_path(state,region,'ink'))
    region['ink_manual']=True
    assert storage.ocr_crop_groups(state,region,'paddle_vl')==[]


def test_thin_verification_crops_are_padded_without_stretching_glyphs(monkeypatch):
    backend=paddle_vl.SpottingBackend()
    seen=[]
    def spots(image,cancel_token):
        seen.append(image)
        return [dict(text='明日',bbox=[100,100,900,900])]
    monkeypatch.setattr(backend,'spots',spots)
    original=Image.new('RGB',(40,480),'black')
    assert backend.verify(original).verdict=='text'
    assert seen[0].size==(160,480)
    assert seen[0].getpixel((60,240))==(0,0,0) and seen[0].getpixel((0,240))==(255,255,255)


def test_lossy_analysis_profile_does_not_destroy_faint_vl_ocr_input(monkeypatch):
    image=Image.new('RGB',(73,39),(198,203,201))
    image.putpixel((15,15),(190,195,193))
    received=[]
    monkeypatch.setattr(models,'ocr',lambda crop,**kwargs:received.append(crop) or '明日')
    assert models.read_ocr_groups([[image]],'paddle_vl','jpg_small')=='明日'
    assert received[0].size==image.size and received[0].tobytes()==image.tobytes()


def test_memory_limits_are_worker_allocator_limits():
    from types import SimpleNamespace
    calls=[]
    cuda=SimpleNamespace(get_device_properties=lambda index:SimpleNamespace(total_memory=16*1024**3),
        set_per_process_memory_fraction=lambda value,device:calls.append((value,device)))
    assert paddle_vl.limit_allocator(SimpleNamespace(cuda=cuda),'low')==4*1024**3
    assert paddle_vl.limit_allocator(SimpleNamespace(cuda=cuda),'balanced')==8*1024**3
    assert calls==[(.25,0),(.5,0)]


def test_oversize_tensor_is_rejected_before_gpu_transfer():
    import torch
    from types import SimpleNamespace
    class Inputs(dict):
        def to(self,device):raise AssertionError('must not transfer to GPU')
    class Processor:
        image_processor=SimpleNamespace(patch_size=14)
        def apply_chat_template(self,*args,**kwargs):return Inputs(image_grid_thw=torch.tensor([[1,200,200]]))
    with pytest.raises(RuntimeError,match='GPU에 올리지'):
        paddle_vl.recognize(SimpleNamespace(device='cpu'),Processor(),Image.new('RGB',(1000,1000)))


def test_time_limited_output_without_eos_is_never_applied():
    import torch
    from types import SimpleNamespace
    class Inputs(dict):
        def to(self,device):return self
    class Processor:
        def apply_chat_template(self,*args,**kwargs):return Inputs(input_ids=torch.tensor([[1]]))
        def decode(self,*args,**kwargs):raise AssertionError('incomplete output must not be decoded')
    class Model:
        device='cpu';generation_config=SimpleNamespace(eos_token_id=2)
        def generate(self,**kwargs):return torch.tensor([[1,99]])
    with pytest.raises(RuntimeError,match='시간 제한'):
        paddle_vl.recognize(Model(),Processor(),Image.new('RGB',(40,40)))


@pytest.mark.parametrize('failed',[False,True])
def test_vl_ocr_releases_memory_when_finished_or_failed(monkeypatch,failed):
    released=[];monkeypatch.setattr(models,'unload',lambda:released.append(True))
    try:
        with models.ocr_scope('paddle_vl'):
            if failed:raise ValueError('test')
    except ValueError:pass
    assert released==[True]


def test_progress_messages_do_not_replace_the_final_ocr_response():
    import io,json,queue
    from types import SimpleNamespace
    from manga_translator.ppocr_gpu import Recognizer
    worker=Recognizer.__new__(Recognizer)
    worker.ready=True;worker.task='ocr';worker.runtime={};worker.responses=queue.Queue()
    worker.process=SimpleNamespace(stdin=io.StringIO())
    messages=[];worker.progress_callback=messages.append
    worker.responses.put(json.dumps({'event':'progress','message':'원문 읽는 중 · 2초'}))
    worker.responses.put(json.dumps({'ok':True,'text':'明日','runtime':{}}))
    assert worker(Image.new('RGB',(30,30)))=='明日'
    assert messages==['원문 읽는 중 · 2초']


@pytest.mark.parametrize('failure',['no_text','timeout','empty'])
def test_false_automatic_region_does_not_stop_later_ocr(tmp_path,monkeypatch,failure):
    import numpy as np
    import app
    from manga_translator import storage,config,pipeline,text_gate
    from manga_translator.ppocr_gpu import NoTextDetected,OCRRegionError
    from types import SimpleNamespace
    monkeypatch.setattr(text_gate,'PageCheck',lambda *args:SimpleNamespace(inspect=lambda *args:{'text':True}))
    monkeypatch.setattr(storage,'DATA',tmp_path);monkeypatch.setattr(config,'DATA',tmp_path)
    monkeypatch.setattr(models,'unload',lambda:None)
    state=storage.create(Image.new('RGB',(200,100),'white'),'fixture.png')
    first=storage.add_region(state,[0,0,80,80],np.full((80,80),255,np.uint8))
    second=storage.add_region(state,[100,0,190,80],np.full((80,90),255,np.uint8))
    storage.save(state)
    monkeypatch.setattr(storage,'prune_empty_auto_regions',lambda state:None)
    monkeypatch.setattr(storage,'ocr_crop_groups',lambda *args:[[Image.new('RGB',(20,20))]])
    calls=[]
    def read(*args,**kwargs):
        calls.append(True)
        if len(calls)==1:
            if failure=='empty':return ''
            raise (NoTextDetected('no writing') if failure=='no_text' else OCRRegionError('PaddleOCR-VL 추론 시간 제한'))
        return '明日の朝'
    monkeypatch.setattr(models,'read_ocr_groups',read)
    result=pipeline.process_page(state['id'],app.JobRequest(action='ocr',ocr_engine='paddle_vl'),lambda *args:None)
    assert len(result['regions'])==1 and result['regions'][0]['source']=='明日の朝'
    assert result['ocr_report']['removed'][0]['id']==first['id']
    assert storage.mask_path(state,first).exists()
    restored,_=storage.undo_edit(result)
    assert first['id'] in {r['id']for r in restored['regions']}
