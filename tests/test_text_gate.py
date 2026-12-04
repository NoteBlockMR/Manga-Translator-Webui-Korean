import numpy as np
from PIL import Image
from manga_translator import text_gate


def test_context_gate_keeps_page_context_for_a_hair_sized_candidate(monkeypatch):
    seen=[]
    detector=text_gate.Detector.__new__(text_gate.Detector)
    def probability(rgb):
        seen.append(rgb.shape[:2])
        return np.zeros(rgb.shape[:2],np.float32)
    detector.probability=probability
    monkeypatch.setattr(text_gate,'detector',lambda:detector)
    page=text_gate.PageCheck(Image.new('RGB',(1500,1800)))
    assert not page.inspect([289,176,317,390])['text']
    assert seen[0]==(1800,1500)
    assert min(seen[-1])>=512


def test_cached_full_page_text_does_not_need_another_inference(monkeypatch):
    from types import SimpleNamespace
    calls=[]
    detector=SimpleNamespace(map_score=text_gate.Detector.map_score,
        probability=lambda rgb:calls.append(True) or np.full(rgb.shape[:2],.9,np.float32),
        inspect_context=lambda *args: (_ for _ in ()).throw(AssertionError('unneeded inference')))
    monkeypatch.setattr(text_gate,'detector',lambda:detector)
    page=text_gate.PageCheck(Image.new('RGB',(800,600)))
    assert page.inspect([100,100,180,200])['text']
    assert page.inspect([300,100,380,200])['text']
    assert calls==[True]


def test_context_gate_obeys_cancellation_before_model_loading(monkeypatch):
    import pytest
    class Cancelled(Exception):pass
    class Token:
        def check(self):raise Cancelled()
    monkeypatch.setattr(text_gate,'detector',lambda: (_ for _ in ()).throw(AssertionError('model loaded')))
    with pytest.raises(Cancelled):text_gate.PageCheck(Image.new('RGB',(500,500)),Token())
