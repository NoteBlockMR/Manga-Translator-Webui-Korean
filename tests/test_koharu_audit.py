import pytest
import torch
from scripts.audit_koharu_layout import resize_masks_on_cpu, THRESHOLDS


@pytest.mark.parametrize('empty',[False, True])
def test_cpu_masks_match_official_postprocessing_with_training_aux_outputs(empty):
    pytest.importorskip('rfdetr')
    from rfdetr.models.postprocess import PostProcess
    torch.manual_seed(47)
    outputs = dict(pred_logits=torch.randn(2,30,4), pred_boxes=torch.rand(2,30,4),
                   pred_masks=torch.randn(2,30,7,9), aux_outputs=[{}], enc_outputs={})
    if empty:
        outputs['pred_logits'].fill_(-30)
    sizes = torch.tensor([[70,90],[80,50]])
    postprocess = PostProcess(num_select=20)
    expected = postprocess(outputs, sizes)
    actual = resize_masks_on_cpu(postprocess, outputs, sizes)
    for old,new in zip(expected,actual):
        selected = torch.tensor([float(score)>=THRESHOLDS[int(label)] for score,label in zip(old['scores'],old['labels'])])
        for key in ('scores','labels','boxes','masks'):
            assert torch.equal(new[key], old[key][selected])
