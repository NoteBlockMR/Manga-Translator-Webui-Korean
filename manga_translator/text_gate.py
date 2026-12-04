"""Independent, non-generative Paddle text detection before VL recognition."""
import cv2
import numpy as np
from . import config

REPO = 'PaddlePaddle/PP-OCRv6_tiny_det_onnx'
REVISION = '2ba1506c0380b8f0b03dd142459aac66d4421f6c'


class Detector:
    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        path=hf_hub_download(REPO,'inference.onnx',revision=REVISION)
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(path,sess_options=options,providers=['CPUExecutionProvider'])
        self.input_name=self.session.get_inputs()[0].name

    def probability(self,rgb):
        h,w=rgb.shape[:2]
        scale=min(3.,max(1.,64/min(h,w)),960/max(h,w))
        rh=max(32,round(h*scale/32)*32);rw=max(32,round(w*scale/32)*32)
        pixels=cv2.resize(rgb[:,:,::-1],(rw,rh)).astype(np.float32)/255.
        pixels=(pixels-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        output=self.session.run(None,{self.input_name:pixels.transpose(2,0,1)[None]})[0]
        return cv2.resize(np.asarray(output).squeeze(),(rgb.shape[1],rgb.shape[0]))

    def score(self,rgb):
        probability=self.probability(rgb)
        return self.map_score(probability)

    @staticmethod
    def map_score(probability):
        if not probability.size:return 0.
        contours,_=cv2.findContours((probability>.2).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        best=0.
        for contour in contours:
            x,y,w,h=cv2.boundingRect(contour)
            if min(w,h)<2 or w*h<8:continue
            selected=np.zeros((h,w),np.uint8)
            cv2.drawContours(selected,[contour-[x,y]],-1,1,-1)
            best=max(best,float(probability[y:y+h,x:x+w][selected>0].mean()))
        return best

    def inspect_context(self,image,bbox,cancel_token=None):
        """Use the original page and a broad contextual tile, never magnify hair alone."""
        rgb=np.array(image.convert('RGB'))
        x,y,r,b=bbox;cx=(x+r)//2;cy=(y+b)//2
        width=max(512,(r-x)*3);height=max(512,(b-y)*2)
        tx=max(0,min(image.width-width,cx-width//2));ty=max(0,min(image.height-height,cy-height//2))
        tr=min(image.width,tx+width);tb=min(image.height,ty+height)
        scores=[]
        for pixels,rect in [(rgb,(x,y,r,b)),(rgb[ty:tb,tx:tr],(x-tx,y-ty,r-tx,b-ty))]:
            if cancel_token:cancel_token.check()
            probability=self.probability(pixels)
            ax,ay,ar,ab=rect
            score=self.map_score(probability[ay:ab,ax:ar])
            scores.append(score)
        return {'text':max(scores)>=.35,'score':max(scores),'scores':scores,'model':REPO,'contextual':True}

    def inspect(self,image,cancel_token=None):
        rgb=np.array(image.convert('RGB'))
        scores=[]
        variants=[rgb]
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
        lab[:,:,0]=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(lab[:,:,0])
        variants.append(cv2.cvtColor(lab,cv2.COLOR_LAB2RGB))
        if np.median(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))<128:variants.append(255-rgb)
        for pixels in variants:
            if cancel_token:cancel_token.check()
            scores.append(self.score(pixels))
            if scores[-1]>=.45:
                return {'text':True,'score':max(scores),'variants':len(scores),'model':REPO}
        return {'text':False,'score':max(scores),'variants':len(scores),'model':REPO}


_detector=None


def detector():
    global _detector
    if _detector is None:_detector=Detector()
    return _detector


def gray_fallback(region):
    hint=region.get('text_color_hint') or []
    return (not region.get('manual') and region.get('detection_source') in ('dark_text','light_text','combined_text')
            and len(hint)==3 and max(hint)-min(hint)<25 and 80<sum(hint)/3<225)


class PageCheck:
    def __init__(self,image,cancel_token=None):
        if cancel_token:cancel_token.check()
        self.image=image
        self.detector=detector()
        self.probability=self.detector.probability(np.array(image.convert('RGB')))

    def inspect(self,bbox,cancel_token=None):
        if cancel_token:cancel_token.check()
        x,y,r,b=bbox
        full=self.detector.map_score(self.probability[y:b,x:r])
        if full>=.35:return dict(text=True,score=full,model=REPO,contextual=True)
        # Full-page scaling can lose small writing. A broad crop confirms the
        # absence while retaining context around thin illustration strokes.
        return self.detector.inspect_context(self.image,bbox,cancel_token)

