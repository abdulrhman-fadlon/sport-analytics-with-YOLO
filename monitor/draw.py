"""الرسم بس: بياخد الفريم والنتيجة من pipeline ويرجّع فريم مرسوم."""
import cv2
import numpy as np
from . import config as cfg


def draw_result(frame, result):
    out = frame.copy()

    # ---- الأوجه ----
    for f in result["faces"]:
        x1, y1, x2, y2 = f["bbox"]
        col = cfg.EMOTION_COL.get(f["emotion"], (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        label = f"#{f['id']} {f['emotion']}" if f["emotion"] else f"#{f['id']}"
        cv2.putText(out, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

        if f["eyes"]:
            eye_col = (0, 0, 255) if f["eyes_closed"] else (255, 255, 0)
            for side in ("left", "right"):
                cv2.polylines(out, [np.array(f["eyes"][side], np.int32)], True, eye_col, 1)

        if cfg.SHOW_VALUES and f["ear"] is not None:
            cv2.putText(out, f"EAR {f['ear']:.2f}  MAR {f['mar']:.2f}", (x1, y2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(out, f"Blinks {f['blinks']}  Yawns {f['yawns']}", (x1, y2 + 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # ---- الموبايل ----
    if cfg.SHOW_WRISTS:
        for wx, wy in result["wrists"]:
            cv2.circle(out, (int(wx), int(wy)), 6, (255, 200, 0), -1)
    for p in result["phones"]:
        x1, y1, x2, y2 = [int(v) for v in p["bbox"]]
        col = (0, 0, 255) if p["holding"] else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if p["conf"] >= cfg.PHONE_STRICT else 1)
        cv2.putText(out, "HOLDING PHONE" if p["holding"] else "PHONE", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

    # ---- العدّاد والتنبيهات (فوق شمال) ----
    cv2.putText(out, f"Faces: {result['face_count']}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    y = 100
    a = result["alerts"]
    for on, text, col, scale in (
        (a["drowsy"], "DROWSY!", (0, 0, 255), 1.4),
        (a["phone"], "PHONE USE!", (0, 0, 255), 1.1),
        (a["yawn"], "YAWNING", (0, 140, 255), 1.0),
        (a["call"], "POSSIBLE CALL (hand at ear)", (0, 140, 255), 0.8),
    ):
        if on:
            cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 3)
            y += int(40 * max(scale, 0.8)) + 5
    return out
