"""Narrow, observable OCR repairs; do not invent names from dubious kana."""
import re


def normalize_japanese_ocr(text):
    # Only repair the repeated adjective pattern; standalone names are untouched.
    text=re.sub(r'小さな([、\s]*)小さみ(?=街|町|村|国|世界|[。？！?!]|$)',r'小さな\1小さな',text)
    text=re.sub(r'『わたじ』(?=の(?:きおく|記憶))','『わたし』',text)
    return text.replace('のきおくがある','の記憶がある')
