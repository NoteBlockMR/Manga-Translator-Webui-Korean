"""Exercise actual hybrid rejection and recovery, including pixel mask output."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import ImageDraw

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from scripts.audit_vision_assist import fixtures
from manga_translator import vision_assist as v


def main():
    out=ROOT/'results/vision_pipeline';out.mkdir(parents=True,exist_ok=True)
    report=[]
    for name,image,expected in fixtures():
        if name not in ('face','outside_pink','vertical','dense'):continue
        candidates=[] if expected else [dict(bbox=[0,0,image.width,image.height],bubble=np.full((image.height,image.width),255,np.uint8))]
        detected,metrics=v.assist(image,candidates)
        overlay=image.copy();draw=ImageDraw.Draw(overlay)
        for region in detected:draw.rectangle(region['bbox'],outline='blue',width=2)
        overlay.save(out/(name+'.png'))
        row=dict(case=name,regions=len(detected),ink_pixels=[int(np.count_nonzero(r.get('ink_override'))) for r in detected],metrics=metrics,
                 passed=bool(detected)==expected and metrics['status']=='complete')
        report.append(row)
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(name,len(detected),row['passed'],metrics['errors'],flush=True)
    if not all(row['passed'] for row in report):raise SystemExit(1)


if __name__=='__main__':main()
