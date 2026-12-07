"""كل الإعدادات في مكان واحد. غيّر هنا بس."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"          # كل الموديلات هنا: scrfd/det_10g.onnx و enet_b0_8_best_vgaf.onnx و face_landmarker.task و yolo*.pt
# (python setup_models.py بيجهّزهم)

# ---------------- الكاميرا ----------------
CAM_SOURCE = "http://192.168.100.10:4747/video"   # رابط DroidCam (WiFi)، أو رقم كاميرا زي 0

# ---------------- كشف الوجوه (SCRFD) ----------------
DET_SIZE = (320, 320)       # (640, 640) أدق وأبطأ
FACE_CONF = 0.5

# ---------------- التعبيرات (HSEmotion) ----------------
EMOTION_MODEL = "enet_b0_8_best_vgaf"
EMOTION_COL = {  # BGR. 6 تعبيرات بس (بدون Contempt و Disgust)
    "Happiness": (0, 200, 0),    "Neutral":  (200, 200, 200),
    "Sadness":   (255, 120, 0),  "Anger":    (0, 0, 255),
    "Fear":      (0, 165, 255),  "Surprise": (0, 255, 255),
}

# ---------------- Landmarks (نعاس + تثاؤب) ----------------
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
LANDMARKER_FILE = "face_landmarker.task"
LANDMARK_MAX_FACES = 3      # أقصى عدد أوجه نحسب لهم نعاس/تثاؤب (الأكبر الأول). أقل = أسرع
LANDMARK_MARGIN = 0.3       # هامش حوالين الوش وقت القص

# الحدود القديمة (EAR و MAR) كانت متظبطة على إحداثيات مطبّعة لصورة 640x480.
# دلوقتي بنحسب بالبكسل (مش بيتأثر بأبعاد الصورة)، فضربناها في 0.75 (= 480/640)
# علشان السلوك يفضل زي ما هو على كاميرتك.
_ASPECT = 0.75

# ---------------- النعاس ----------------
EAR_THRESHOLD = 0.20 * _ASPECT     # أقل من كده = العين مقفولة
DROWSY_SECONDS = 1.5               # قفل أطول من كده = نعاس (أقصر = رمشة)

# ---------------- التثاؤب ----------------
YAWN_WINDOW_SEC = 10.0
YAWN_WARMUP_SEC = 2.0
YAWN_HOLD_SEC = 1.5
YAWN_THRESHOLD = 0.18 * _ASPECT
YAWN_MIN_DURATION = 0.5
YAWN_MIN_PEAK = 0.35 * _ASPECT
YAWN_MAX_UNSTABLE = 0.15
YAWN_JUMP = 0.15 * _ASPECT

# ---------------- تتبع الأوجه (علشان كل وش ياخد رقم ثابت) ----------------
TRACK_IOU = 0.3
TRACK_MAX_AGE = 1.5         # ثواني قبل ما نمسح وش اختفى

# ---------------- الموبايل (YOLO + pose) ----------------
PHONE_ENABLED = True
PHONE_MODELS = ["yolo26m.pt", "yolo11m.pt"]       # بيجرب بالترتيب. الأكبر أدق وأبطأ
POSE_MODELS = ["yolo26m-pose.pt", "yolo11m-pose.pt"]
PHONE_CONF = 0.15           # أقل حد للكشف (حساس)
PHONE_STRICT = 0.35         # أقل من كده بيتحسب "ماسكه" بس لو معصم قريب منه
PHONE_IMGSZ = 640
PHONE_CLASS = 67            # "cell phone" في COCO
HAND_CROP = True            # تكبير حوالين المعصم وإعادة الكشف
HAND_CROP_RATIO = 0.4
NEAR_FACE_X, NEAR_FACE_Y = 0.6, 0.3
EAR_OUT, EAR_IN = 0.6, 0.2  # منطقة الودن (نسبة من عرض الوش)
CALL_WINDOW, CALL_NEEDED = 6, 4   # "مكالمة محتملة": 4 من آخر 6
SHOW_WRISTS = True

# ---------------- الرسم ----------------
SHOW_VALUES = True          # يعرض EAR و MAR تحت كل وش (مفيد وإنت بتظبط)
BEEP_COOLDOWN = 1.0
