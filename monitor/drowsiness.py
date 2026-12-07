"""النعاس والرمش من EAR (نسبة فتح العين). المنطق من DL-task.py مع إصلاح الريسيت لما الوش يختفي."""
import numpy as np
from . import config as cfg

# ترتيب النقط p1..p6 زي ما هو في DL-task.py
RIGHT_EYE = [33, 159, 158, 133, 153, 145]
LEFT_EYE = [362, 380, 374, 263, 386, 385]


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _ear(pts, idx):
    p1, p2, p3, p4, p5, p6 = (pts[i] for i in idx)
    return (_dist(p2, p6) + _dist(p3, p5)) / (2 * max(_dist(p1, p4), 1e-6))


def compute_ear(pts):
    """متوسط EAR للعينين، بالبكسل (مش بيتأثر بأبعاد الصورة)."""
    return (_ear(pts, RIGHT_EYE) + _ear(pts, LEFT_EYE)) / 2


class DrowsinessState:
    def __init__(self):
        self.eye_closed = False
        self.closed_start = None
        self.blinks = 0
        self.drowsy = False

    def lost(self):
        """الوش أو الـ landmarks اختفت: نرجّع الحالة (علشان ما يطلعش نعاس غلط لما الوش يرجع)."""
        self.eye_closed, self.closed_start, self.drowsy = False, None, False

    def update(self, t, ear):
        if ear < cfg.EAR_THRESHOLD:
            if not self.eye_closed:
                self.eye_closed, self.closed_start = True, t
            elif t - self.closed_start >= cfg.DROWSY_SECONDS:
                self.drowsy = True
        else:
            if self.eye_closed and self.closed_start is not None \
                    and t - self.closed_start < cfg.DROWSY_SECONDS:
                self.blinks += 1
            self.eye_closed, self.closed_start, self.drowsy = False, None, False
