"""تعبير الوش: HSEmotion (EfficientNet-B0). بنختار من 6 تعبيرات بس."""
import cv2
import numpy as np
from . import config as cfg
from .model_files import ensure_emotion


def crop_face(frame, bbox, margin=0.1):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cx1, cy1 = int(max(0, x1 - bw * margin)), int(max(0, y1 - bh * margin))
    cx2, cy2 = int(min(w, x2 + bw * margin)), int(min(h, y2 + bh * margin))
    return frame[cy1:cy2, cx1:cx2]


class EmotionClassifier:
    def __init__(self):
        import hsemotion_onnx.facial_emotions as hs
        path = ensure_emotion(cfg.EMOTION_MODEL)
        hs.get_model_path = lambda name, _p=path: _p   # المكتبة تقرا من models بدل ~/.hsemotion
        self.fer = hs.HSEmotionRecognizer(model_name=cfg.EMOTION_MODEL)
        self.allowed = [i for i, c in self.fer.idx_to_class.items() if c in cfg.EMOTION_COL]

    def classify(self, frame, boxes):
        """قائمة تعبيرات بنفس ترتيب boxes (None لو القص فاضي)."""
        out = [None] * len(boxes)
        crops, idx = [], []
        for i, b in enumerate(boxes):
            c = crop_face(frame, b)
            if c.size:
                crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
                idx.append(i)
        if crops:
            _, logits = self.fer.predict_multi_emotions(crops, logits=True)
            for i, row in zip(idx, logits):
                k = self.allowed[int(np.argmax(row[self.allowed]))]
                out[i] = self.fer.idx_to_class[k]
        return out
