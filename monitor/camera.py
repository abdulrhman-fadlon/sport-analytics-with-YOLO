"""قراءة آخر فريم بس من الكاميرا (بتمنع التأخير)."""
import threading
import cv2


class LatestFrame:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.frame, self.count, self.running = None, 0, self.cap.isOpened()
        if self.running:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                self.running = False
                break
            with self.lock:
                self.frame, self.count = f, self.count + 1

    def read(self):
        """(شغالة؟, آخر فريم, رقمه)"""
        with self.lock:
            return self.running, self.frame, self.count

    def release(self):
        self.running = False
        self.cap.release()
