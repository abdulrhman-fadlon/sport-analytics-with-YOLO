"""FaceLandmarker (MediaPipe): بيشتغل مرة واحدة لكل وش، والنعاس والتثاؤب ياخدوا نقطه."""
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from . import config as cfg
from .model_files import ensure_landmarker

# نقط كونتور العين (للرسم)
RIGHT_EYE_ALL = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_ALL = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]


class LandmarkExtractor:
    def __init__(self):
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=ensure_landmarker()),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1))

    def extract(self, frame, bbox):
        """نقط الوش (478 x 2) بالبكسل بإحداثيات الصورة الأصلية، أو None."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        m = cfg.LANDMARK_MARGIN
        cx1, cy1 = int(max(0, x1 - bw * m)), int(max(0, y1 - bh * m))
        cx2, cy2 = int(min(w, x2 + bw * m)), int(min(h, y2 + bh * m))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        ch, cw = crop.shape[:2]
        return np.array([[cx1 + p.x * cw, cy1 + p.y * ch] for p in res.face_landmarks[0]],
                        dtype=np.float32)

    def close(self):
        self.landmarker.close()
