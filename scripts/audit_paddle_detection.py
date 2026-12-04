"""Compare official Paddle detection on original and contrast-enhanced copies.

This is a diagnostic, not an alternate production detector. No work data changes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from manga_translator import config
from scripts.overlap_fixture import fixture_font

REPO='PaddlePaddle/PP-OCRv6_medium_det_onnx'
REVISION='61323801669c338b7891481ec7bac61ce31b576a'


def contrast_copy(rgb):
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    lab[:,:,0]=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(lab[:,:,0])
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)


def probability_map(session,rgb):
    h,w=rgb.shape[:2];scale=min(1.,1536/max(h,w))
    rh=max(32,round(h*scale/32)*32);rw=max(32,round(w*scale/32)*32)
    # Official inference.yml: BGR DecodeImage then ImageNet normalization.
    tensor=cv2.resize(rgb[:,:,::-1],(rw,rh)).astype(np.float32)/255.
    tensor=(tensor-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    output=session.run(None,{session.get_inputs()[0].name:tensor.transpose(2,0,1)[None]})[0]
    return cv2.resize(np.asarray(output).squeeze(),(w,h))


def line_boxes(probability):
    contours,_=cv2.findContours((probability>.2).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for contour in contours:
        x,y,w,h=cv2.boundingRect(contour)
        if min(w,h)<2:continue
        mask=np.zeros((h,w),np.uint8);cv2.drawContours(mask,[contour-[x,y]],-1,1,-1)
        score=float(probability[y:y+h,x:x+w][mask>0].mean())
        if score>=.45:boxes.append(dict(bbox=[x,y,x+w,y+h],score=score))
    # Deliberately report raw DB cores: no polygon unclip or paragraph grouping.
    return boxes


def fixtures():
    text='画像の文字を読み取ります。'
    for opacity in (1.,.35,.2,.1,.05,.03):
        image=Image.new('RGBA',(560,190),(190,215,205,255))
        layer=Image.new('RGBA',image.size);draw=ImageDraw.Draw(layer)
        for row in range(3):draw.text((15,10+row*55),text,font=fixture_font(24),fill=(0,0,0,round(255*opacity)))
        yield str(opacity),np.array(Image.alpha_composite(image,layer).convert('RGB'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results/paddle_detection')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    model=hf_hub_download(REPO,'inference.onnx',revision=REVISION)
    options=ort.SessionOptions();options.intra_op_num_threads=4
    session=ort.InferenceSession(model,sess_options=options,providers=['CPUExecutionProvider'])
    cases=[(args.image.stem,np.array(Image.open(args.image).convert('RGB')))] if args.image else list(fixtures())
    report=dict(repo=REPO,revision=REVISION,backend='ONNX CPU',scope='raw text-line probability cores; not full OCR or ground-truth accuracy',cases=[])
    for name,rgb in cases:
        case=dict(name=name,variants=[])
        for variant,pixels in [('original',rgb),('clahe',contrast_copy(rgb))]:
            started=time.monotonic();probability=probability_map(session,pixels);boxes=line_boxes(probability)
            draw_image=Image.fromarray(rgb);draw=ImageDraw.Draw(draw_image)
            for box in boxes:draw.rectangle(box['bbox'],outline='blue',width=2)
            draw_image.save(args.output/(name+'_'+variant+'.png'))
            row=dict(variant=variant,lines=len(boxes),boxes=boxes,seconds=round(time.monotonic()-started,2))
            case['variants'].append(row);print(name,variant,len(boxes),row['seconds'],flush=True)
        report['cases'].append(case)
        (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':main()
