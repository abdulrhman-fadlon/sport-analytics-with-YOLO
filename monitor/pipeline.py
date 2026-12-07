"""بيجمع كل الـ features: process(frame, t) بيرجّع dict (JSON-friendly)، ومفيهوش رسم ولا نافذة.
بيتستخدم من main_cv.py دلوقتي، ومن Flask بعدين."""
from . import config as cfg
from .drowsiness import DrowsinessState, compute_ear
from .yawning import YawnState, compute_mar
from .landmarks import RIGHT_EYE_ALL, LEFT_EYE_ALL
from .tracker import SimpleTracker


class _FaceState:
    def __init__(self):
        self.drowsy = DrowsinessState()
        self.yawn = YawnState()


class DriverMonitor:
    def __init__(self, faces=None, emotions=None, landmarks=None, phone=None,
                 use_emotions=True, use_landmarks=True, use_phone=None):
        # الباراميترات الأولى للاختبار/الاستبدال. لو None بنبني الافتراضي.
        use_phone = cfg.PHONE_ENABLED if use_phone is None else use_phone
        if faces is None:
            from .faces import FaceDetector
            faces = FaceDetector()
        if emotions is None and use_emotions:
            from .emotions import EmotionClassifier
            emotions = EmotionClassifier()
        if landmarks is None and use_landmarks:
            from .landmarks import LandmarkExtractor
            landmarks = LandmarkExtractor()
        if phone is None and use_phone:
            from .phone import PhoneDetector
            phone = PhoneDetector()
        self.faces, self.emotions, self.landmarks, self.phone = faces, emotions, landmarks, phone
        self.tracker = SimpleTracker()
        self.states = {}

    def process(self, frame, t):
        boxes = self.faces.detect(frame)
        ids, dead = self.tracker.update(boxes, t)
        for tid in dead:
            self.states.pop(tid, None)

        emotions = self.emotions.classify(frame, boxes) if self.emotions else [None] * len(boxes)

        faces_out = []
        for rank, (box, tid, emo) in enumerate(zip(boxes, ids, emotions)):
            st = self.states.setdefault(tid, _FaceState())
            pts = None
            if self.landmarks is not None and rank < cfg.LANDMARK_MAX_FACES:
                pts = self.landmarks.extract(frame, box)

            ear = mar = None
            yawning = calibrating = False
            eyes = None
            if pts is None:
                st.drowsy.lost()
                st.yawn.lost(t)
            else:
                ear, mar = compute_ear(pts), compute_mar(pts)
                st.drowsy.update(t, ear)
                status = st.yawn.update(t, mar)
                yawning, calibrating = status == "POSSIBLE YAWNING", status == "CALIBRATING"
                eyes = {"left": pts[LEFT_EYE_ALL].astype(int).tolist(),
                        "right": pts[RIGHT_EYE_ALL].astype(int).tolist()}

            faces_out.append({
                "id": int(tid),
                "bbox": [int(v) for v in box],
                "emotion": emo,
                "ear": None if ear is None else round(ear, 3),
                "mar": None if mar is None else round(mar, 3),
                "eyes_closed": bool(st.drowsy.eye_closed),
                "drowsy": bool(st.drowsy.drowsy),
                "blinks": int(st.drowsy.blinks),
                "yawning": bool(yawning),
                "yawn_calibrating": bool(calibrating),
                "yawns": int(st.yawn.count),
                "eyes": eyes,
            })

        ph = self.phone.get() if self.phone else {"phones": [], "wrists": [], "alert": False, "call": False}
        if self.phone:
            self.phone.submit(frame, boxes)

        return {
            "t": float(t),
            "face_count": len(faces_out),
            "faces": faces_out,
            "phones": ph["phones"],
            "wrists": ph["wrists"],
            "alerts": {
                "drowsy": any(f["drowsy"] for f in faces_out),
                "yawn": any(f["yawning"] for f in faces_out),
                "phone": bool(ph["alert"]),
                "call": bool(ph["call"]),
            },
        }

    def close(self):
        if self.landmarks is not None:
            self.landmarks.close()
        if self.phone is not None:
            self.phone.close()
