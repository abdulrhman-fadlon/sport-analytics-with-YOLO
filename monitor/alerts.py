"""تنبيه صوتي (ويندوز). على أنظمة تانية مش بيعمل صوت."""
import threading
import time
from . import config as cfg

try:
    import winsound
except ImportError:            # مش ويندوز
    winsound = None


class Beeper:
    def __init__(self):
        self.last = 0.0

    def beep(self):
        now = time.time()
        if winsound is None or now - self.last < cfg.BEEP_COOLDOWN:
            return
        self.last = now
        threading.Thread(target=winsound.Beep, args=(1000, 500), daemon=True).start()
