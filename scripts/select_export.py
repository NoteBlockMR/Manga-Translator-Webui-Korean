"""Show a native folder or ZIP save dialog in its own GUI process."""
import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    kind = sys.argv[1]
    initial = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home()
    if not initial.is_dir():
        initial = initial.parent if initial.parent.is_dir() else Path.home()
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    try:
        if kind == 'folder':
            selected = filedialog.askdirectory(parent=root, title='번역 결과를 저장할 폴더 선택', initialdir=str(initial), mustexist=True)
        elif kind == 'zip':
            selected = filedialog.asksaveasfilename(parent=root, title='번역 결과를 다른 ZIP으로 저장', initialdir=str(initial),
                initialfile='manga-translated.zip', defaultextension='.zip', filetypes=[('ZIP archive', '*.zip')], confirmoverwrite=True)
        else:
            raise ValueError('Unsupported export format')
        print(json.dumps({'path': selected or None, 'overwrite': bool(selected and kind == 'zip' and Path(selected).exists())}, ensure_ascii=False), flush=True)
    finally:
        root.destroy()


if __name__ == '__main__':
    main()
