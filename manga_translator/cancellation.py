from contextlib import contextmanager
import threading


class JobCancelled(Exception):
    pass


class CancelToken:
    def __init__(self):
        self.event = threading.Event()
        self.lock = threading.Lock()
        self.closers = set()

    def check(self):
        if self.event.is_set():
            raise JobCancelled('사용자가 작업을 취소했습니다.')

    def cancel(self):
        with self.lock:
            self.event.set()
            closers = list(self.closers)
        for close in closers:
            try:
                close()
            except Exception:
                pass

    @contextmanager
    def track(self, close):
        with self.lock:
            self.check()
            self.closers.add(close)
        try:
            yield
        finally:
            with self.lock:
                self.closers.discard(close)
