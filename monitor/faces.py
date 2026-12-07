"""كشف الوجوه: SCRFD من InsightFace (حزمة buffalo_l)."""
from insightface.app import FaceAnalysis
from . import config as cfg
from .model_files import ensure_scrfd


class FaceDetector:
    def __init__(self):
        # name = مسار فولدر models/scrfd (فيه det_10g.onnx بس) بدل كاش InsightFace
        self.app = FaceAnalysis(name=ensure_scrfd(), allowed_modules=["detection"],
                                providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=cfg.DET_SIZE)

    def detect(self, frame):
        """قائمة صناديق [x1, y1, x2, y2] (float) من الأكبر للأصغر."""
        boxes = [f.bbox.astype(float) for f in self.app.get(frame)
                 if f.det_score >= cfg.FACE_CONF]
        boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
        return boxes
