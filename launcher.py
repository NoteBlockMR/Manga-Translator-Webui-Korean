"""Launch the local WebUI and open a browser after HTTP startup completes."""
import os
import socket
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = 'http://127.0.0.1:8000'


def is_our_server():
    try:
        with urllib.request.urlopen(URL, timeout=1) as response:
            page = response.read(128_000).decode('utf-8')
            return any(name in page for name in ('만화 번역툴', '초대형소녀 역식툴', '말풍선 공방'))
    except (OSError, UnicodeError, urllib.error.URLError):
        return False


def open_when_ready():
    for _ in range(120):
        if is_our_server():
            webbrowser.open(URL)
            return
        time.sleep(.5)
    print(f'브라우저가 열리지 않으면 직접 접속하세요: {URL}', flush=True)


def main():
    os.chdir(ROOT)
    if is_our_server():
        print(f'이미 실행 중입니다: {URL}', flush=True)
        print('코드를 업데이트했다면 기존 서버 창에서 Ctrl+C로 종료한 뒤 start.bat을 다시 실행하고 브라우저에서 Ctrl+F5를 누르세요.', flush=True)
        webbrowser.open(URL)
        return
    with socket.socket() as probe:
        if probe.connect_ex(('127.0.0.1', 8000)) == 0:
            raise RuntimeError('8000 포트를 다른 프로그램이 사용 중입니다. 해당 프로그램을 종료한 뒤 다시 실행하세요.')
    import uvicorn
    print(f'만화 번역툴을 시작합니다: {URL}\n종료하려면 이 창에서 Ctrl+C를 누르세요.', flush=True)
    threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run('app:app', host='127.0.0.1', port=8000)


if __name__ == '__main__':
    main()
