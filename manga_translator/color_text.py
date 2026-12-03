"""Detect repeated colored glyph rows, keeping textured background out of OCR."""
import cv2
import numpy as np
from .text_evidence import aligned_glyphs


def neutral_dark_seed(rgb, soft=False):
    pixels = rgb.astype(np.float32)
    background = cv2.GaussianBlur(pixels, (31, 31), 0)
    contrast = np.mean(background-pixels, axis=2)
    ratios = pixels/np.maximum(background, 1)
    # Translucent black darkens all background channels by a similar ratio.
    # Saturated pink/red fills change channel ratios and stay in their own path.
    neutral = np.max(ratios, axis=2)-np.min(ratios, axis=2) <= (.3 if soft else .22)
    gray = np.mean(pixels, axis=2)
    minimum = cv2.erode(gray, np.ones((11, 11), np.uint8))
    core = gray <= minimum+(np.mean(background, axis=2)-minimum)*(.9 if soft else .6)
    return ((contrast >= (8 if soft else 12)) & neutral & core).astype(np.uint8)*255


def contrast_seed(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    background = cv2.GaussianBlur(gray, (31, 31), 0)
    minimum = cv2.erode(gray, np.ones((11, 11), np.uint8))
    return ((background-gray >= 8) & (gray <= minimum+(background-minimum)*.9)).astype(np.uint8)*255


def distinct_ink(first, second):
    """Spatial overlap alone cannot identify duplicate glyphs of different inks."""
    a = first.get('text_color_hint')
    b = second.get('text_color_hint')
    if a is None and first.get('detection_source') == 'outlined_text':
        a = [255, 255, 255]
    if b is None and second.get('detection_source') == 'outlined_text':
        b = [255, 255, 255]
    return a is not None and b is not None and np.max(np.abs(np.array(a, dtype=float)-np.array(b, dtype=float))) > 80


def color_seed(rgb, hint, soft=False):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    hint_hsv=cv2.cvtColor(np.array([[hint]],np.uint8),cv2.COLOR_RGB2HSV)[0,0]
    if hint_hsv[1]<50 and hint_hsv[2]<200:
        return neutral_dark_seed(rgb, soft)
    hue=int(hint_hsv[0])
    distance=np.abs(hsv[:,:,0].astype(np.int16)-hue)
    distance=np.minimum(distance,180-distance)
    return ((distance<=10)&(hsv[:,:,1]>=90)&(hsv[:,:,2]>=55)).astype(np.uint8)*255


def detect_color_text(rgb):
    if np.max(rgb.max(axis=2)-rgb.min(axis=2))<40:return []
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    saturated=(hsv[:,:,1]>=110)&(hsv[:,:,2]>=80)
    result=[]
    for band in range(12):
        seed=(saturated&(hsv[:,:,0]//15==band)).astype(np.uint8)
        count=int(seed.sum())
        if count<60 or count>seed.size*.45:continue
        projection=seed.sum(axis=1)
        active=projection>=max(4,float(projection.max())*.08)
        ranges=[];start=None
        for row,on in enumerate(np.r_[active,False]):
            if on and start is None:start=row
            if not on and start is not None:ranges.append([start,row]);start=None
        joined=[]
        for y,bottom in ranges:
            if joined and y-joined[-1][1]<=1:joined[-1][1]=bottom
            else:joined.append([y,bottom])
        rows=[]
        for y,bottom in joined:
            yy,xx=np.nonzero(seed[y:bottom])
            if not len(xx):continue
            x,right=int(xx.min()),int(xx.max())+1
            height=bottom-y
            if height<5 or right-x<height*3:continue
            patch=seed[y:bottom,x:right]
            if not .03<=np.mean(patch) <= .6 or not aligned_glyphs(patch,minimum=4):continue
            rows.append([x,y,right,bottom])
        groups=[]
        for row in rows:
            previous=groups[-1][-1] if groups else None
            if previous and row[1]-previous[3]<=max(row[3]-row[1],previous[3]-previous[1])*1.8 and min(row[2],previous[2])-max(row[0],previous[0])>=min(row[2]-row[0],previous[2]-previous[0])*.5:
                groups[-1].append(row)
            else:groups.append([row])
        for group in groups:
            # Require multiple rows to avoid colorful artwork masquerading as a caption.
            if len(group)<2:continue
            x,y,r,b=min(a[0] for a in group),min(a[1] for a in group),max(a[2] for a in group),max(a[3] for a in group)
            values=rgb[y:b,x:r][seed[y:b,x:r]>0]
            hint=np.median(values,axis=0).astype(np.uint8).tolist()
            x1,y1,x2,y2=max(0,x-8),max(0,y-8),min(rgb.shape[1],r+8),min(rgb.shape[0],b+8)
            result.append({'bbox':[x1,y1,x2,y2],'bubble':np.full((y2-y1,x2-x1),255,np.uint8),
                'text_bbox':[x,y,r,b],'text_direction':'horizontal','confidence':0.,'refined':False,
                'detection_source':'color_text','text_color_hint':hint,'color_text_lines':group,'ink_mode':'auto'})
    return result


def combine_color_regions(regions, colored):
    for item in colored:
        x,y,r,b=item['text_bbox']
        def overlap(region):
            ax,ay,ar,ab=region.get('text_bbox') or region['bbox']
            area=max(0,min(r,ar)-max(x,ax))*max(0,min(b,ab)-max(y,ay))
            return area/max(1,(ar-ax)*(ab-ay)),area/max(1,(r-x)*(b-y))
        # A partial fallback must not replace or duplicate the complete caption.
        if any(not distinct_ink(item, region) and region.get('text_bbox') and overlap(region)[1]>=.9 and overlap(region)[0]<.9 for region in regions):
            continue
        regions=[region for region in regions if distinct_ink(item, region) or overlap(region)[0]<.9]
        regions.append(item)
    return regions
