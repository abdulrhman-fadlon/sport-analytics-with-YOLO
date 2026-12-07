"""تتبع بسيط (IoU): كل وش ياخد رقم ثابت بين الفريمات، علشان حالة النعاس والتثاؤب متتلخبطش."""
from . import config as cfg


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class SimpleTracker:
    def __init__(self):
        self.tracks = {}        # id -> (box, last_seen_t)
        self.next_id = 1

    def update(self, boxes, t):
        """بيرجّع (ids بنفس ترتيب boxes، ids اتمسحت)."""
        ids, used = [None] * len(boxes), set()
        pairs = sorted(((iou(b, tb), i, tid) for i, b in enumerate(boxes)
                        for tid, (tb, _) in self.tracks.items()), reverse=True)
        for score, i, tid in pairs:
            if score < cfg.TRACK_IOU:
                break
            if ids[i] is None and tid not in used:
                ids[i] = tid
                used.add(tid)
        for i in range(len(boxes)):
            if ids[i] is None:
                ids[i] = self.next_id
                self.next_id += 1
        for i, b in enumerate(boxes):
            self.tracks[ids[i]] = (b, t)
        dead = [tid for tid, (_, lt) in self.tracks.items() if t - lt > cfg.TRACK_MAX_AGE]
        for tid in dead:
            del self.tracks[tid]
        return ids, dead
