"""Show a Windows-native folder dialog in its own GUI process."""
import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    initial = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home()
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    try:
        selected = filedialog.askdirectory(parent=root, title='만화 폴더 선택',
                                           initialdir=str(initial), mustexist=True)
        print(json.dumps({'path': selected or None}, ensure_ascii=False), flush=True)
    finally:
        root.destroy()


if __name__ == '__main__':
    main()
