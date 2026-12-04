"""Run authored crop OCR cases and record exact text plus observed GPU memory."""
import json
import sys
import time
import unicodedata
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from manga_translator.ppocr_gpu import Recognizer
from manga_translator.gpu_memory import MemoryTrace
from scripts.overlap_fixture import COLUMNS, vertical_paragraph, fixture_font


def normalized(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def fixtures():
    text = ''.join(COLUMNS)
    image, _ = vertical_paragraph()
    yield 'vertical', image, text
    yield 'inverse_vertical', ImageOps.invert(image), text
    lines = ['ここにも沢山生命体が住んでるみたいだね。', '明日はみんなで小さな町を歩こう。']
    for name, rows in [('horizontal', lines), ('long', lines*5)]:
        image = Image.new('RGB', (800, len(rows)*45+20), 'white')
        draw = ImageDraw.Draw(image)
        for index, row in enumerate(rows):
            draw.text((10, index*45), row, font=fixture_font(28), fill='black')
        yield name, image, ''.join(rows)
    image=Image.new('RGB',(75,580),'#748298');draw=ImageDraw.Draw(image)
    text='明日はみんなで歩こう'
    for index,char in enumerate(text):
        draw.text((15,index*52),char,font=fixture_font(35),fill='#ef68b5',stroke_width=1,stroke_fill='white')
    yield 'pink_vertical',image,text


def main():
    destination=ROOT/'results/hayai_audit'
    destination.mkdir(parents=True,exist_ok=True)
    report={'model':'Hayai v2.7 Supernova','cases':[]}
    worker=None
    try:
        with MemoryTrace('hayai') as memory:
            worker=Recognizer('hayai_worker.py')
            for name,image,expected in fixtures():
                image.save(destination/(name+'.png'))
                start=time.monotonic()
                actual=worker(image)
                row=dict(case=name,expected=expected,actual=actual,exact=normalized(actual)==normalized(expected),seconds=round(time.monotonic()-start,2))
                report['cases'].append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
            report['runtime']=worker.runtime
    finally:
        if worker is not None:worker.close()
        if 'memory' in locals():report['memory']=memory.after_release()
        (destination/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
