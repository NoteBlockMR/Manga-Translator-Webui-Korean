"""Group learned text-line boxes without joining separate dialogue balloons."""
import cv2
import numpy as np


def _balloon_anchor(box, balloons):
    x,y,r,b=box;best=None;best_area=None
    for index,balloon in enumerate(balloons):
        bx,by,br,bb=balloon['bbox']
        ix,iy,ir,ib=max(x,bx),max(y,by),min(r,br),min(b,bb)
        if ir<=ix or ib<=iy:continue
        coverage=np.count_nonzero(balloon['bubble'][iy-by:ib-by,ix-bx:ir-bx])/max(1,(r-x)*(b-y))
        area=np.count_nonzero(balloon['bubble'])
        if coverage>=.9 and (best_area is None or area<best_area):best,best_area=index,area
    return best


def group_lines(lines, rgb, balloons=None, separate_vertical_lines=False):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    parents = list(range(len(lines)))
    anchors=[_balloon_anchor(line['bbox'],balloons or []) for line in lines]
    group_anchors=[{anchor} if anchor is not None else set() for anchor in anchors]
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def vertical(box):
        return box[3]-box[1] > (box[2]-box[0])*1.5
    for i, a in enumerate(lines):
        ax, ay, ar, ab = a['bbox'];av = vertical(a['bbox'])
        for j in range(i):
            b=lines[j];bx,by,br,bb=b['bbox']
            if av != vertical(b['bbox']):
                continue
            if av and separate_vertical_lines:
                continue
            if len(group_anchors[root(i)] | group_anchors[root(j)])>1:
                continue
            overlap = max(0, min(ab,bb)-max(ay,by)) if av else max(0,min(ar,br)-max(ax,bx))
            shorter = min(ab-ay,bb-by) if av else min(ar-ax,br-bx)
            thickness = min(ar-ax,br-bx) if av else min(ab-ay,bb-by)
            gap = max(ax,bx)-min(ar,br) if av else max(ay,by)-min(ab,bb)
            max_gap=thickness*(.35 if av else .65)
            if overlap < shorter*.6 or gap > max_gap or gap < -thickness*.5:
                continue
            if av and abs(ay-by)>max(thickness*1.5,shorter*.2):
                continue
            if av:
                mid=round((max(ax,bx)+min(ar,br))/2)
                strip=gray[max(ay,by):min(ab,bb),max(0,mid-1):mid+2]
            else:
                mid=round((max(ay,by)+min(ab,bb))/2)
                strip=gray[max(0,mid-1):mid+2,max(ax,bx):min(ar,br)]
            if not strip.size:
                continue
            # A drawn separator between two balloons must not be crossed.
            patches=[gray[ay:ab,ax:ar],gray[by:bb,bx:br]]
            dark=[np.median(p)<128 for p in patches]
            if dark[0]!=dark[1] or np.mean(strip < 128 if dark[0] else strip >= 128)<.65:
                continue
            first,second=root(i),root(j)
            if first!=second:
                parents[first]=second
                group_anchors[second]|=group_anchors[first]
    grouped={}
    for i,line in enumerate(lines):grouped.setdefault(root(i),[]).append(line)
    blocks=[]
    for group in grouped.values():
        boxes=[g['bbox'] for g in group]
        blocks.append({'bbox':[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)],
                       'confidence':max(g['confidence'] for g in group),
                       'text_direction':'vertical' if vertical(boxes[0]) else 'horizontal'})
    return blocks


def reconcile_balloons(balloons, blocks, rgb, negative_text=True, min_confidence=.82):
    height,width=rgb.shape[:2]
    assignments=[_balloon_anchor(block['bbox'],balloons) for block in blocks]
    result=[]
    for block,anchor in zip(blocks,assignments):
        if anchor is None and block['confidence'] < min_confidence:
            continue
        x,y,r,b=block['bbox']
        patch=rgb[y:b,x:r]
        dark=np.median(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY))<128
        if dark and not negative_text and anchor is None:continue
        # Multiple separate text blocks in one segmentation instance get their
        # own bounded masks, rather than one merged translation.
        if anchor is not None and assignments.count(anchor)==1:
            item=dict(balloons[anchor])
        else:
            pad=max(6,min(18,round(min(r-x,b-y)*.25)))
            x1,y1,x2,y2=max(0,x-pad),max(0,y-pad),min(width,r+pad),min(height,b+pad)
            mask=np.full((y2-y1,x2-x1),255,np.uint8)
            if anchor is not None:
                candidate=balloons[anchor];bx,by,br,bb=candidate['bbox']
                clipped=np.zeros_like(mask);ix,iy,ir,ib=max(x1,bx),max(y1,by),min(x2,br),min(y2,bb)
                clipped[iy-y1:ib-y1,ix-x1:ir-x1]=candidate['bubble'][iy-by:ib-by,ix-bx:ir-bx]
                mask=clipped
            item={'bbox':[x1,y1,x2,y2],'bubble':mask,'refined':False}
        item.update(confidence=block['confidence'],detection_source='text_model',text_bbox=block['bbox'],
                    text_direction=block['text_direction'],ink_mode='light_on_dark' if dark else 'dark_on_light')
        result.append(item)
    return result
