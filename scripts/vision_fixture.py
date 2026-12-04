"""Authored neutral image fixtures for vision detection audits."""
import math
from PIL import Image, ImageDraw
from scripts.overlap_fixture import fixture_font, vertical_paragraph
from scripts.audit_small_caption import fixture as dense_caption

def fixtures():
    image = Image.new('RGB', (512, 640), '#d9e0e7')
    draw = ImageDraw.Draw(image)
    draw.ellipse((70, 40, 442, 570), fill='#faf7f2', outline='black', width=3)
    draw.polygon([(70, 250), (70, 40), (420, 40), (445, 260), (340, 150), (265, 280), (180, 150)], fill='#22212a')
    for x in (160, 340):
        draw.ellipse((x-42, 300, x+42, 335), outline='black', width=3)
        draw.ellipse((x-12, 303, x+12, 330), fill='black')
    draw.arc((160, 420, 350, 490), 10, 170, fill='black', width=3)
    yield 'face', image, False
    image = Image.new('RGB', (512, 640), 'white')
    draw = ImageDraw.Draw(image)
    for y in range(30, 600, 65):
        for x in range(30, 480, 65):
            draw.rectangle((x, y, x+35, y+42), outline='black', width=3)
    yield 'windows', image, False
    image = Image.new('RGB', (512, 640), 'white')
    draw = ImageDraw.Draw(image)
    for degrees in range(0, 360, 5):
        angle = math.radians(degrees)
        draw.line((256+110*math.cos(angle), 320+150*math.sin(angle),
                   256+600*math.cos(angle), 320+700*math.sin(angle)), fill='black', width=2)
    yield 'rays', image, False
    yield 'dense', dense_caption(), True
    yield 'vertical', vertical_paragraph()[0], True
    image = Image.new('RGB', (512, 640), '#748298')
    draw = ImageDraw.Draw(image)
    draw.ellipse((250, 130, 500, 550), fill='#a9b4ca', outline='#263041', width=4)
    for row, char in enumerate('明日はみんなで歩こう'):
        draw.text((45, 20+row*48), char, font=fixture_font(35), fill='#ef68b5', stroke_width=1, stroke_fill='white')
    yield 'outside_pink', image, True
