"""Create exact, non-sensitive text fixtures for end-to-end manga audits."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

from manga_translator.config import font_path


COLUMNS = ['その後必死にお仕事を', 'がんばった。', 'ただこの女はそれを楽し',
           'んでいるらしく俺は日常', '生活のついでに。']


def fixture_font(size):
    root = Path(__file__).resolve().parent.parent
    candidates = [root/'fonts/NotoSansJP-VF.ttf', Path('C:/Windows/Fonts/meiryo.ttc'),
                  Path('C:/Windows/Fonts/msgothic.ttc'), Path('/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc')]
    candidates.append(Path(font_path()))
    for path in candidates:
        if not path.is_file():
            continue
        font = ImageFont.truetype(str(path), size)
        missing = bytes(font.getmask('\uffff'))
        if all(bytes(font.getmask(char)) != missing for char in set(''.join(COLUMNS))):
            return font
    raise RuntimeError('The audit needs a Japanese font that covers every fixture character.')


def vertical_paragraph(negative=False, scale=2):
    image = Image.new('RGB', (240, 380), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((6, 5, 233, 374), outline='black', width=3)
    font = fixture_font(22)
    boxes = []
    for column, text in enumerate(COLUMNS):
        x, y = 187-column*35, 27
        for row, char in enumerate(text):
            draw.text((x, y+row*26), char, font=font, fill='black')
        boxes.append([x, y, x+24, y+len(text)*26+4])
    if negative:
        from PIL import ImageOps
        image = ImageOps.invert(image)
    if scale != 1:
        image = image.resize((image.width*scale, image.height*scale), Image.Resampling.NEAREST)
        boxes = [[coordinate*scale for coordinate in box] for box in boxes]
    return image, boxes
