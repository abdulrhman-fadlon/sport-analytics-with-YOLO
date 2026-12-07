"""كل الموديلات جوه فولدر models. أي موديل ناقص بيتجاب بالترتيب ده:
1) موجود في models  2) منسوخ من الكاش القديم على الجهاز  3) بيتحمّل من النت.
تقدر تشغّل  python setup_models.py  مرة واحدة تجهّزهم كلهم."""
import shutil
import urllib.request
import zipfile
from pathlib import Path
from . import config as cfg

SCRFD_FILE = "det_10g.onnx"
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip"
EMOTION_URL = ("https://github.com/HSE-asavchenko/face-emotion-recognition/blob/main/"
               "models/affectnet_emotions/onnx/{name}.onnx?raw=true")


def _models():
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return cfg.MODELS_DIR


def ensure_scrfd():
    """بيرجّع فولدر فيه det_10g.onnx بس (SCRFD). InsightFace بيقبل مسار فولدر مباشرة."""
    d = _models() / "scrfd"
    f = d / SCRFD_FILE
    if f.exists():
        return str(d)
    d.mkdir(parents=True, exist_ok=True)
    legacy = Path.home() / ".insightface" / "models" / "buffalo_l" / SCRFD_FILE
    if legacy.exists():
        shutil.copy2(legacy, f)
        return str(d)
    print("Downloading buffalo_l.zip (فيه SCRFD) ...")
    tmp = d / "buffalo_l.zip"
    urllib.request.urlretrieve(BUFFALO_URL, str(tmp))
    with zipfile.ZipFile(tmp) as z:
        member = next(n for n in z.namelist() if n.endswith(SCRFD_FILE))
        with z.open(member) as src, open(f, "wb") as dst:
            shutil.copyfileobj(src, dst)
    tmp.unlink()
    return str(d)


def ensure_emotion(name):
    f = _models() / f"{name}.onnx"
    if f.exists():
        return str(f)
    legacy = Path.home() / ".hsemotion" / f"{name}.onnx"
    if legacy.exists():
        shutil.copy2(legacy, f)
        return str(f)
    print("Downloading", name, "...")
    urllib.request.urlretrieve(EMOTION_URL.format(name=name), str(f))
    return str(f)


def ensure_landmarker():
    f = _models() / cfg.LANDMARKER_FILE
    if not f.exists():
        print("Downloading", cfg.LANDMARKER_FILE, "...")
        urllib.request.urlretrieve(cfg.LANDMARKER_URL, str(f))
    return str(f)


def ensure_yolo(name):
    """YOLO بيحمّل لفولدر التشغيل، فبننقله لـ models."""
    f = _models() / name
    if f.exists():
        return str(f)
    here = Path(name)
    if not here.exists():
        from ultralytics import YOLO
        YOLO(name)                       # بينزّل الملف جنب مكان التشغيل
    if here.exists():
        shutil.move(str(here), str(f))
        return str(f)
    raise FileNotFoundError(f"{name} مش موجود في {cfg.MODELS_DIR}")


def import_from(folder):
    """ينسخ أي موديلات جاهزة من فولدر (مثلاً فولدر faces القديم) لـ models."""
    folder = Path(folder)
    copied = []
    for p in folder.iterdir():
        if p.suffix not in (".pt", ".task", ".onnx"):
            continue
        dest = (_models() / "scrfd" / p.name) if p.name == SCRFD_FILE else (_models() / p.name)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            copied.append(p.name)
    return copied
