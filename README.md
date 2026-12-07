# Driver Monitor

Run: `python main_cv.py` (or `python main_cv.py 0` for webcam 0)

## Structure
| File | Job |
|---|---|
| `monitor/config.py` | all settings (camera URL, thresholds, model names) |
| `monitor/camera.py` | latest-frame reader |
| `monitor/faces.py` | face detection (SCRFD) |
| `monitor/emotions.py` | 6 emotions (HSEmotion) |
| `monitor/landmarks.py` | FaceLandmarker, once per face |
| `monitor/drowsiness.py` | EAR, blinks, drowsiness |
| `monitor/yawning.py` | MAR, yawning |
| `monitor/phone.py` | phone + hand detection (YOLO + pose) |
| `monitor/tracker.py` | stable id per face |
| `monitor/pipeline.py` | `DriverMonitor.process(frame, t)` -> dict (JSON-friendly) |
| `monitor/draw.py` | drawing only |
| `monitor/alerts.py` | beep |
| `monitor/model_files.py` | finds / copies / downloads every model into `models/` |
| `setup_models.py` | prepares all models once |
| `main_cv.py` | local window (for testing) |

Flask later: `from monitor.pipeline import DriverMonitor`, build it once, call `process()` per frame, return the dict as JSON.

## Models (all inside `models/`)
```
models/
  scrfd/det_10g.onnx          face detection (SCRFD)
  enet_b0_8_best_vgaf.onnx    emotions (HSEmotion)
  face_landmarker.task        landmarks (MediaPipe)
  yolo26m.pt                  phone
  yolo26m-pose.pt             wrists
```
Run `python setup_models.py` once. Add `--from <folder>` to copy ready files from an old folder.
