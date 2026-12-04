"""Measure PaddleOCR-VL 1.6 on authored OCR and spotting cases."""
import json
import argparse
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from manga_translator import config
from manga_translator.ppocr_gpu import Recognizer
from manga_translator.gpu_memory import MemoryTrace
from scripts.audit_hayai import fixtures,normalized
from scripts.vision_fixture import fixtures as vision_fixtures


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--memory-mode',choices=['low','balanced'],default='low')
    parser.add_argument('--output',type=Path,default=ROOT/'results/paddle_vl_audit')
    args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    config.DATA=out
    report={'memory_mode':args.memory_mode,'cases':[]};worker=None
    try:
        with MemoryTrace('paddleocr-vl-1.6', track_ollama=False) as memory:
            worker=Recognizer('paddle_vl_worker.py')
            worker.memory_mode=args.memory_mode
            for name,image,expected in fixtures():
                started=time.monotonic()
                try:
                    actual=worker(image)
                    row=dict(case=name,task='ocr',expected=expected,actual=actual,exact=normalized(actual)==normalized(expected))
                except Exception as exc:row=dict(case=name,error=str(exc))
                row['seconds']=round(time.monotonic()-started,2);report['cases'].append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
                (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
            worker.task='spotting'
            for name,image,expected in vision_fixtures():
                if name not in ('face','dense','outside_pink'):continue
                started=time.monotonic()
                try:row=dict(case=name,task='spotting',expected_text=expected,actual=worker(image))
                except Exception as exc:row=dict(case=name,error=str(exc))
                row['seconds']=round(time.monotonic()-started,2);report['cases'].append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
                (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
            report['runtime']=worker.runtime
    finally:
        if worker is not None:worker.close()
        if 'memory' in locals():report['memory']=memory.after_release()
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
