"""كشف مسك الموبايل: YOLO (cell phone) + YOLO pose (المعاصم). موديلات جاهزة متدربة على COCO."""
import threading
import time
from collections import deque
import numpy as np
from . import config as cfg
from .model_files import ensure_yolo


def iou_ioa(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return (inter / union if union > 0 else 0.0,
            inter / min(area_a, area_b) if min(area_a, area_b) > 0 else 0.0)


def merge_phones(dets):
    """بيشيل التكرار (نفس الموبايل من الصورة الكاملة ومن crop المعصم)."""
    keep = []
    for box, conf in sorted(dets, key=lambda d: -d[1]):
        if not any((lambda i, o: i > 0.5 or o > 0.8)(*iou_ioa(box, k)) for k, _ in keep):
            keep.append((box, conf))
    return keep


def hand_crop_boxes(wrists, w, h):
    half = int(cfg.HAND_CROP_RATIO * min(w, h) / 2)
    boxes = []
    for wx, wy in wrists:
        x1, y1 = int(max(0, wx - half)), int(max(0, wy - half))
        x2, y2 = int(min(w, wx + half)), int(min(h, wy + half))
        if x2 - x1 > 32 and y2 - y1 > 32:
            boxes.append((x1, y1, x2, y2))
    return boxes


def wrist_near(box, wrists):
    x1, y1, x2, y2 = [float(v) for v in box]
    margin = max(x2 - x1, y2 - y1)
    for wx, wy in wrists:
        dx = max(x1 - wx, 0, wx - x2)
        dy = max(y1 - wy, 0, wy - y2)
        if (dx * dx + dy * dy) ** 0.5 <= margin:
            return True
    return False


def is_holding(box, conf, wrists, face_boxes):
    """"ماسكه حد" لو معصم قريب منه، أو قريب من وش (مكالمة) بشرط ثقة كفاية."""
    if wrist_near(box, wrists):
        return True
    if conf < cfg.PHONE_STRICT:
        return False
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    for fx1, fy1, fx2, fy2 in face_boxes:
        fw, fh = fx2 - fx1, fy2 - fy1
        if (fx1 - cfg.NEAR_FACE_X * fw <= cx <= fx2 + cfg.NEAR_FACE_X * fw and
                fy1 - cfg.NEAR_FACE_Y * fh <= cy <= fy2 + cfg.NEAR_FACE_Y * fh):
            return True
    return False


def hand_at_ear(wrists, face_boxes):
    """معصم عند الودن حتى لو الموبايل مش باين: "مكالمة محتملة"."""
    for wx, wy in wrists:
        for fx1, fy1, fx2, fy2 in face_boxes:
            fw, fh = fx2 - fx1, fy2 - fy1
            if not (fy1 + 0.1 * fh <= wy <= fy2 + 0.4 * fh):
                continue
            if (fx1 - cfg.EAR_OUT * fw <= wx <= fx1 + cfg.EAR_IN * fw or
                    fx2 - cfg.EAR_IN * fw <= wx <= fx2 + cfg.EAR_OUT * fw):
                return True
    return False


class PhoneDetector:
    """بيشغّل الكشف في thread لوحده علشان الفيديو ما يقطّعش. submit() كل فريم، و get() آخر نتيجة."""

    def __init__(self):
        from ultralytics import YOLO       # import هنا: المشروع يشتغل من غيره لو الموبايل مقفول
        self.phone_model = self._load(YOLO, cfg.PHONE_MODELS)
        self.pose_model = self._load(YOLO, cfg.POSE_MODELS)
        self.lock = threading.Lock()
        self.job, self.cache, self.wrists = None, [], []
        self.hist = deque(maxlen=3)                       # موبايل: 2 من آخر 3
        self.call_hist = deque(maxlen=cfg.CALL_WINDOW)    # مكالمة: 4 من آخر 6
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _load(YOLO, names):
        for n in names:
            try:
                return YOLO(ensure_yolo(n))
            except Exception as e:
                print(f"تعذر تحميل {n}: {e}")
        raise SystemExit("مفيش موديل اشتغل من: " + ", ".join(names))

    def _detect(self, frame):
        h, w = frame.shape[:2]
        pr = self.pose_model(frame, conf=0.25, imgsz=cfg.PHONE_IMGSZ, verbose=False)[0]
        wrists = []
        if pr.keypoints is not None and pr.keypoints.data.shape[0] > 0:
            for person in pr.keypoints.data.cpu().numpy():      # (17, 3)
                for k in (9, 10):                               # المعصمين
                    x, y, c = person[k]
                    if c >= 0.3:
                        wrists.append((float(x), float(y)))

        r = self.phone_model(frame, conf=cfg.PHONE_CONF, classes=[cfg.PHONE_CLASS],
                             imgsz=cfg.PHONE_IMGSZ, verbose=False)[0]
        dets = list(zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()))

        if cfg.HAND_CROP and wrists:
            boxes = hand_crop_boxes(wrists[:6], w, h)
            if boxes:
                crops = [np.ascontiguousarray(frame[y1:y2, x1:x2]) for x1, y1, x2, y2 in boxes]
                results = self.phone_model(crops, conf=cfg.PHONE_CONF, classes=[cfg.PHONE_CLASS],
                                           imgsz=cfg.PHONE_IMGSZ, verbose=False)
                for (ox, oy, _, _), rr in zip(boxes, results):
                    for b, c in zip(rr.boxes.xyxy.cpu().numpy().tolist(),
                                    rr.boxes.conf.cpu().numpy().tolist()):
                        dets.append(([b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy], c))
        return merge_phones(dets), wrists

    def submit(self, frame, face_boxes):
        with self.lock:
            self.job = (frame.copy(), [list(map(float, b)) for b in face_boxes])

    def _loop(self):
        while self._run:
            with self.lock:
                job, self.job = self.job, None
            if job is None:
                time.sleep(0.01)
                continue
            frame, face_boxes = job
            phones, wrists = self._detect(frame)
            res = [{"bbox": [float(v) for v in box], "conf": float(conf),
                    "holding": is_holding(box, conf, wrists, face_boxes)} for box, conf in phones]
            ear = hand_at_ear(wrists, face_boxes)
            with self.lock:
                self.cache, self.wrists = res, [list(w) for w in wrists]
                self.hist.append(any(p["holding"] for p in res))
                self.call_hist.append(ear)

    def get(self):
        with self.lock:
            return {"phones": list(self.cache), "wrists": list(self.wrists),
                    "alert": sum(self.hist) >= 2,
                    "call": sum(self.call_hist) >= cfg.CALL_NEEDED}

    def close(self):
        self._run = False
