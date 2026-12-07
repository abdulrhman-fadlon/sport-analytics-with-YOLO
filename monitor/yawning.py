"""التثاؤب من MAR (نسبة فتح الفم). المنطق (baseline متكيّف + مدة + استقرار) من YAWNING.py."""
from collections import deque
import numpy as np
from . import config as cfg


def compute_mar(pts):
    """ارتفاع الفم ÷ عرضه، بالبكسل."""
    h = np.hypot(*(pts[13] - pts[14]))
    w = max(float(np.hypot(*(pts[61] - pts[291]))), 1e-6)
    return float(h) / w


class YawnState:
    def __init__(self):
        self.buf = deque()                  # (time, smoothed MAR, raw MAR)
        self.recent = deque(maxlen=5)
        self.last_detect_t = -np.inf
        self.count = 0

    def reset(self):
        self.buf.clear()
        self.recent.clear()

    def lost(self, t):
        # لو الوش اختفى أكتر من ثانيتين نبدأ من الأول
        if self.buf and t - self.buf[-1][0] > 2.0:
            self.reset()

    def update(self, t, mar):
        """بيرجّع: "CALIBRATING" أو "POSSIBLE YAWNING" أو "NO ALERT"."""
        self.recent.append(mar)
        smooth = float(np.median(self.recent))
        self.buf.append((t, smooth, mar))
        while t - self.buf[0][0] > cfg.YAWN_WINDOW_SEC:
            self.buf.popleft()

        if t - self.buf[0][0] < cfg.YAWN_WARMUP_SEC:
            return "CALIBRATING"

        times = np.array([b[0] for b in self.buf])
        smoothed = np.array([b[1] for b in self.buf])
        raw = np.array([b[2] for b in self.buf])

        baseline = np.percentile(smoothed, 20)
        change = smoothed - baseline
        active = change > cfg.YAWN_THRESHOLD

        detected = False
        if active[-1]:
            start = len(active) - 1
            while start > 0 and active[start - 1]:
                start -= 1
            duration = times[-1] - times[start]
            peak_change = change[start:].max()
            segment = raw[start:]
            if (duration >= cfg.YAWN_MIN_DURATION
                    and peak_change >= cfg.YAWN_MIN_PEAK and len(segment) >= 3):
                unstable = np.mean(np.abs(np.diff(segment)) > cfg.YAWN_JUMP)
                detected = unstable < cfg.YAWN_MAX_UNSTABLE

        if detected:
            if t - self.last_detect_t > cfg.YAWN_HOLD_SEC:
                self.count += 1             # تثاؤبة جديدة
            self.last_detect_t = t

        if t - self.last_detect_t <= cfg.YAWN_HOLD_SEC:
            return "POSSIBLE YAWNING"
        return "NO ALERT"
