"""Group learned text-line boxes without joining separate dialogue balloons."""
import cv2
import numpy as np
from .text_evidence import has_text_layout
from .color_text import distinct_ink
from .enclosed_text import complete_anchor_columns


def split_vertical_boxes(lines, rgb, force=False, column_gap=None):
    """Split columns already fused into one detector box before line grouping."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    result=[]
    for line in lines:
        x,y,r,b=line['bbox'];patch=gray[y:b,x:r]
        if not patch.size:continue
        dark=np.median(patch)<128
        background=float(np.percentile(patch,25 if dark else 75))
        ink=(patch>background+40) if dark else (patch<background-40)
        count,labels,stats,_=cv2.connectedComponentsWithStats(ink.astype(np.uint8),8)
        clean=np.zeros_like(ink);sizes=[]
        for i in range(1,count):
            cx,cy,w,h,area=map(int,stats[i])
            if area<2 or (h>patch.shape[0]*.8 and w<=2) or (w>patch.shape[1]*.8 and h<=2):continue
            roi=clean[cy:cy+h,cx:cx+w]
            roi[labels[cy:cy+h,cx:cx+w]==i]=True
            sizes.append(max(w,h))
        if not sizes:result.append(line);continue
        size=max(4,float(np.percentile(sizes,65)))
        active=np.sum(clean,axis=0)>=2
        spans=[];start=None
        for col,on in enumerate(np.r_[active,False]):
            if on and start is None:start=col
            if not on and start is not None:spans.append([start,col]);start=None
        gap_limit=column_gap if column_gap is not None else max(2,round(size*(.18 if force else .65)))
        bands=[]
        for left,right in spans:
            if bands and left-bands[-1][1]<gap_limit:bands[-1][1]=right
            else:bands.append([left,right])
        # Rejoin narrow disconnected radicals of one glyph.
        merged=[]
        for left,right in bands:
            nearby = merged and (column_gap is None or left-merged[-1][1] <= max(2, size*.5))
            if nearby and (right-left<size*.4 or merged[-1][1]-merged[-1][0]<size*.4):merged[-1][1]=right
            else:merged.append([left,right])
        boxes=[]
        for left,right in merged:
            yy,_=np.nonzero(clean[:,left:right])
            if not len(yy):continue
            top,bottom=int(yy.min()),int(yy.max())+1
            if column_gap is not None and bottom-top < size*.75 and right-left < size*.5:
                # An isolated speck / balloon corner must not invalidate all
                # real columns or widen a column into an adjacent dialogue.
                continue
            if bottom-top<max(size*1.5,(right-left)*1.4):boxes=[];break
            boxes.append([x+left,y+top,x+right,y+bottom])
        if len(boxes)<2:result.append(line);continue
        for box in boxes:result.append({**line,'bbox':box,'text_direction':'vertical'})
    return result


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


def sparse_vertical_lines(lines, rgb):
    """Recover isolated columns on almost-uniform pages without model scores."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if max(np.mean(gray>=240),np.mean(gray<=15))<.9:return lines
    height,width=gray.shape
    columns=split_vertical_boxes([{'bbox':[0,0,width,height],'confidence':0.}],rgb,True)
    if len(columns)<2:return lines
    result=list(lines)
    for column in columns:
        x,y,r,b=column['bbox']
        x1,y1,x2,y2=max(0,x-4),max(0,y-4),min(width,r+4),min(height,b+4)
        patch=rgb[y1:y2,x1:x2]
        if not has_text_layout(patch,np.full(patch.shape[:2],255,np.uint8)):continue
        covered = [a for a in result if a['bbox'][0] <= x and a['bbox'][1] <= y and a['bbox'][2] >= r and a['bbox'][3] >= b and
                   a['bbox'][2]-a['bbox'][0] <= (r-x)*3]
        if covered:
            for a in covered:
                if a['confidence'] < .82:
                    a['detection_source'] = 'sparse_text'
            continue
        # Replace partial views of this column, rather than adding a second
        # overlapping block or letting an 80%-covered box suppress its ends.
        matched = [a for a in result if a['bbox'][3]-a['bbox'][1] > (a['bbox'][2]-a['bbox'][0])*1.5 and
                   a['bbox'][2]-a['bbox'][0] <= (r-x)*3 and
                   min(r,a['bbox'][2])-max(x,a['bbox'][0]) >= min(r-x,a['bbox'][2]-a['bbox'][0])*.7 and
                   min(b,a['bbox'][3])-max(y,a['bbox'][1]) >= min(b-y,a['bbox'][3]-a['bbox'][1])*.5]
        result = [a for a in result if not any(a is item for item in matched)]
        result.append({**column,'detection_source':'sparse_text'})
    return result


def group_lines(lines, rgb, balloons=None, separate_vertical_lines=False):
    lines=complete_anchor_columns(lines, rgb, balloons or [], split_vertical_boxes)
    lines=split_vertical_boxes(lines,rgb,separate_vertical_lines)
    lines=merge_overlapping_lines(lines, balloons)
    lines=sparse_vertical_lines(lines,rgb)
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
            if av and anchors[i] is not None and anchors[i] == anchors[j] and (balloons or [])[anchors[i]].get('detection_source') == 'enclosed_text':
                max_gap = thickness*.85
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
        sources = {g.get('detection_source') for g in group}
        source = next(iter(sources)) if len(sources) == 1 and sources <= {'sparse_text', 'enclosed_text'} else 'text_model'
        blocks.append({'bbox':[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)],
                       'confidence':max(g['confidence'] for g in group),
                       'detection_source':source,
                       'text_direction':'vertical' if vertical(boxes[0]) else 'horizontal'})
    return blocks


def merge_overlapping_lines(lines, balloons=None):
    """Reunite overlapping views of one text line, never adjacent columns."""
    result = [dict(line, bbox=list(line['bbox'])) for line in lines]
    changed = True
    while changed:
        changed = False
        for i, first in enumerate(result):
            x, y, r, b = first['bbox']
            vertical = b-y > (r-x)*1.5
            for j in range(i+1, len(result)):
                ax, ay, ar, ab = result[j]['bbox']
                intersection = max(0, min(r, ar)-max(x, ax))*max(0, min(b, ab)-max(y, ay))
                contained = intersection >= min((r-x)*(b-y), (ar-ax)*(ab-ay))*.9
                if not contained and vertical != (ab-ay > (ar-ax)*1.5):
                    continue
                cross = min(r, ar)-max(x, ax) if vertical else min(b, ab)-max(y, ay)
                cross_sizes = (r-x, ar-ax) if vertical else (b-y, ab-ay)
                along = min(b, ab)-max(y, ay) if vertical else min(r, ar)-max(x, ax)
                along_size = min(b-y, ab-ay) if vertical else min(r-x, ar-ax)
                if not contained and (cross < max(cross_sizes)*.8 or along < along_size*.25):
                    continue
                anchors = [_balloon_anchor(line['bbox'], balloons or []) for line in (first, result[j])]
                if all(anchor is not None for anchor in anchors) and anchors[0] != anchors[1]:
                    continue
                first['bbox'] = [min(x, ax), min(y, ay), max(r, ar), max(b, ab)]
                first['confidence'] = max(first['confidence'], result[j]['confidence'])
                result.pop(j)
                changed = True
                break
            if changed:
                break
    return result


def deduplicate_regions(regions):
    """Suppress automatic copies by text coordinates, not OCR string equality."""
    def box(region):
        return region.get('text_bbox') or region['bbox']
    def area(region):
        x, y, r, b = box(region)
        return (r-x)*(b-y)
    kept = []
    for item in sorted(regions, key=area, reverse=True):
        x, y, r, b = box(item)
        duplicate = False
        for other in kept:
            if distinct_ink(item, other):
                continue
            ax, ay, ar, ab = box(other)
            intersection = max(0, min(r, ar)-max(x, ax))*max(0, min(b, ab)-max(y, ay))
            # A paragraph and one nested column have different widths and can
            # even have different aspect-ratio directions. Both still contain
            # exactly the same glyphs in their intersection.
            if intersection >= area(item)*.9:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    kept_ids = {id(item) for item in kept}
    return [item for item in regions if id(item) in kept_ids]


def reconcile_balloons(balloons, blocks, rgb, negative_text=True, min_confidence=.82):
    height,width=rgb.shape[:2]
    assignments=[_balloon_anchor(block['bbox'],balloons) for block in blocks]
    result=[]
    for block,anchor in zip(blocks,assignments):
        if anchor is None and block['confidence'] < min_confidence and block.get('detection_source')!='sparse_text':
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
        item.update(confidence=block['confidence'],detection_source=block.get('detection_source','text_model'),text_bbox=block['bbox'],
                    text_direction=block['text_direction'],ink_mode='light_on_dark' if dark else 'dark_on_light')
        result.append(item)
    # Neighboring independent columns must not share pixels in padded masks.
    for item in result:
        if item['text_direction']!='vertical':continue
        x,y,r,b=item['text_bbox'];bx,_,br,_=item['bbox']
        for other in result:
            if other is item or other['text_direction']!='vertical':continue
            ox,oy,orr,ob=other['text_bbox']
            if min(b,ob)<=max(y,oy):continue
            if ox>=r:
                cut=max(0,min(br-bx,(r+ox)//2-bx));item['bubble'][:,cut:]=0
            elif orr<=x:
                cut=max(0,min(br-bx,(orr+x+1)//2-bx));item['bubble'][:,:cut]=0
    return result
