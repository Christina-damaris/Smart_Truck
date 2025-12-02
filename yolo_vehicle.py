
import os
os.environ["TORCH_HOME"] = "E:/torch_cache"  

import cv2
import torch
import threading
import time
import numpy as np
from collections import deque
from queue import Queue, Empty
from ultralytics import YOLO
import mediapipe as mp
import pyttsx3
DEBUG = True
FRAME_INTERVAL = 0.03  


driver_cam_index = 0   
road_cam_index   = 1  
YOLO_WEIGHTS   = "yolov8n.pt"
MIDAS_VARIANT  = "MiDaS_small" 
PRESET_SPEED_MPS = 40.0 / 3.6   
EYE_AR_THRESH            = 0.22
EYE_CLOSED_MIN_SEC       = 1.5
DISTRACT_HARD_LEFT_X     = 0.30
DISTRACT_HARD_RIGHT_X    = 0.70
DISTRACT_SOFT_LEFT_X     = 0.35
DISTRACT_SOFT_RIGHT_X    = 0.65
GAZE_SMOOTH_FRAMES       = 5
EAR_SMOOTH_FRAMES        = 5
ALERT_COOLDOWN_DISTRACT  = 2.5
ALERT_COOLDOWN_DROWSY    = 1.5

DRAW_DEPTH_TEXT = True
tts_queue = Queue()
engine = pyttsx3.init(driverName='sapi5')
engine.setProperty("rate", 170)
engine.setProperty("volume", 1.0)
try:
    engine.startLoop(False)
except Exception as e:
    if DEBUG: print("[TTS] startLoop(False) warning:", e)

def speak_alert(text: str):
    tts_queue.put(text)

def pump_tts_engine():
    drained = False
    try:
        for _ in range(3):
            msg = tts_queue.get_nowait()
            engine.say(msg)
            drained = True
    except Empty:
        pass
    try:
        engine.iterate()
    except Exception as e:
        if DEBUG: print("[TTS] iterate error:", e)
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(landmarks, eye_points, w, h):
    p1 = landmarks[eye_points[1]]; p2 = landmarks[eye_points[2]]
    p3 = landmarks[eye_points[5]]; p4 = landmarks[eye_points[4]]
    p5 = landmarks[eye_points[0]]; p6 = landmarks[eye_points[3]]
    p1 = (int(p1.x*w), int(p1.y*h)); p2 = (int(p2.x*w), int(p2.y*h))
    p3 = (int(p3.x*w), int(p3.y*h)); p4 = (int(p4.x*w), int(p4.y*h))
    p5 = (int(p5.x*w), int(p5.y*h)); p6 = (int(p6.x*w), int(p6.y*h))
    denom = max(1.0, abs(p1[0]-p6[0]))
    ear = (abs(p2[1]-p4[1]) + abs(p3[1]-p5[1])) / (2.0 * denom)
    return ear
print("[INFO] Loading YOLO and MiDaS models...")
yolo_model = YOLO(YOLO_WEIGHTS)

midas = torch.hub.load("intel-isl/MiDaS", MIDAS_VARIANT, trust_repo=True)
midas.eval()
midas_tfms_all = torch.hub.load("intel-isl/MiDaS", "transforms")
midas_transform = midas_tfms_all.small_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    midas.to(device)
except Exception:
    pass
latest_driver_frame = None
latest_road_frame   = None
yolo_result = None
depth_map   = None

driver_lock = threading.Lock()
road_lock   = threading.Lock()
yolo_lock   = threading.Lock()
depth_lock  = threading.Lock()
stop_event  = threading.Event()
def capture_frames(cam_index, is_driver=True):
    global latest_driver_frame, latest_road_frame
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[ERROR] Camera {cam_index} not available")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.01); continue
        ts = time.time()
        if is_driver:
            with driver_lock: latest_driver_frame = (frame.copy(), ts)
        else:
            with road_lock:   latest_road_frame   = (frame.copy(), ts)
        time.sleep(FRAME_INTERVAL)
    cap.release()
def yolo_inference():
    global yolo_result
    while not stop_event.is_set():
        with road_lock: road_pair = latest_road_frame
        if road_pair is None:
            time.sleep(0.01); continue
        frame, ts = road_pair
        try:
            res = yolo_model(frame, verbose=False)[0]
            with yolo_lock: yolo_result = (res, ts)
            if DEBUG:
                n = len(res.boxes) if res.boxes is not None else 0
                print(f"[YOLO] detections={n} (ts={ts:.3f})")
        except Exception as e:
            print("[YOLO] inference error:", e)
            time.sleep(0.05)
def depth_inference():
    global depth_map
    while not stop_event.is_set():
        with road_lock: road_pair = latest_road_frame
        if road_pair is None:
            time.sleep(0.01); continue
        frame, ts = road_pair
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_batch = midas_transform(rgb).to(device).unsqueeze(0)
            with torch.no_grad():
                prediction = midas(input_batch)
                pred = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=frame.shape[:2],
                    mode="bicubic",
                    align_corners=False
                ).squeeze()
            depth_np = pred.detach().cpu().numpy()
            with depth_lock: depth_map = (depth_np, ts)
            if DEBUG: print(f"[MiDaS] depth computed (ts={ts:.3f})")
        except Exception as e:
            print("[MiDaS] error:", e)
            time.sleep(0.05)
def estimate_distance_and_ttc(box, depth_np, speed_mps=PRESET_SPEED_MPS):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    h, w = depth_np.shape
    cx = int(np.clip(cx, 0, w - 1))
    cy = int(np.clip(cy, 0, h - 1))
    roi = depth_np[max(0, cy-3):min(h, cy+4), max(0, cx-3):min(w, cx+4)]
    if roi.size == 0:
        return None, None
    val = float(np.median(roi))
    ttc = (val / speed_mps) if speed_mps > 0 else None
    return val, ttc
threads = [
    threading.Thread(target=capture_frames, args=(driver_cam_index, True),  daemon=True),
    threading.Thread(target=capture_frames, args=(road_cam_index,   False), daemon=True),
    threading.Thread(target=yolo_inference, daemon=True),
    threading.Thread(target=depth_inference, daemon=True),
]
for t in threads: t.start()
print("[INFO] System started. Press 'q' to quit windows.")
drowsy_start_time = None
last_drowsy_alert_time   = 0.0
last_distract_alert_time = 0.0
prev_driver_state        = "Attentive"

ear_history  = deque(maxlen=EAR_SMOOTH_FRAMES)
gaze_history = deque(maxlen=GAZE_SMOOTH_FRAMES)

def driver_state_from_landmarks(lm, frame_shape):
    h, w, _ = frame_shape
    def ear(eye_idx):
        p = [lm[i] for i in eye_idx]
        p1,p2,p3,p4,p5,p6 = p[1],p[2],p[5],p[4],p[0],p[3]
        p1=(int(p1.x*w),int(p1.y*h)); p2=(int(p2.x*w),int(p2.y*h))
        p3=(int(p3.x*w),int(p3.y*h)); p4=(int(p4.x*w),int(p4.y*h))
        p5=(int(p5.x*w),int(p5.y*h)); p6=(int(p6.x*w),int(p6.y*h))
        denom = max(1.0, abs(p1[0]-p6[0]))
        return (abs(p2[1]-p4[1]) + abs(p3[1]-p5[1])) / (2.0 * denom)
    avg_ear = (ear(LEFT_EYE) + ear(RIGHT_EYE)) / 2.0
    ear_history.append(avg_ear)
    ear_smooth = sum(ear_history) / len(ear_history)
    nose_x = lm[1].x
    gaze_history.append(nose_x)
    nose_x_smooth = sum(gaze_history) / len(gaze_history)

    if   nose_x_smooth < DISTRACT_HARD_LEFT_X or nose_x_smooth > DISTRACT_HARD_RIGHT_X:
        gaze_state = "Distracted-Hard"
    elif nose_x_smooth < DISTRACT_SOFT_LEFT_X or nose_x_smooth > DISTRACT_SOFT_RIGHT_X:
        gaze_state = "Distracted-Soft"
    else:
        gaze_state = "Attentive"
    return gaze_state, ear_smooth, nose_x_smooth
try:
    while True:
        now = time.time()
        with driver_lock: drv_pair = latest_driver_frame
        with road_lock:   road_pair = latest_road_frame
        if drv_pair is None or road_pair is None:
            pump_tts_engine()
            time.sleep(0.01); continue

        frame_driver, _ = drv_pair
        frame_road,   _ = road_pair
        driver_state = "Attentive"
        try:
            rgb_drv = cv2.cvtColor(frame_driver, cv2.COLOR_BGR2RGB)
            drv_res = face_mesh.process(rgb_drv)
            if drv_res.multi_face_landmarks:
                lm = drv_res.multi_face_landmarks[0].landmark
                gaze_state, ear_smooth, nose_x_smooth = driver_state_from_landmarks(lm, frame_driver.shape)
                if ear_smooth < EYE_AR_THRESH:
                    if drowsy_start_time is None:
                        drowsy_start_time = now
                    elif (now - drowsy_start_time) >= EYE_CLOSED_MIN_SEC:
                        driver_state = "Drowsy"
                        if (now - last_drowsy_alert_time) >= ALERT_COOLDOWN_DROWSY:
                            speak_alert("Drowsiness detected. Please wake up and focus on the road.")
                            last_drowsy_alert_time = now
                else:
                    drowsy_start_time = None
                if driver_state != "Drowsy":
                    if gaze_state == "Distracted-Hard":
                        driver_state = "Distracted-Hard"
                        if (now - last_distract_alert_time) >= ALERT_COOLDOWN_DISTRACT:
                            speak_alert("Warning. Eyes off road. Look straight ahead.")
                            last_distract_alert_time = now
                    elif gaze_state == "Distracted-Soft":
                        driver_state = "Distracted-Soft"
                        if (now - last_distract_alert_time) >= ALERT_COOLDOWN_DISTRACT:
                            speak_alert("Caution. Please keep your eyes on the road.")
                            last_distract_alert_time = now
                x_norm = nose_x_smooth
                x_px = int(x_norm * frame_driver.shape[1])
                for x_norm_line, color in [
                    (DISTRACT_SOFT_LEFT_X,  (0,255,255)),
                    (DISTRACT_SOFT_RIGHT_X, (0,255,255)),
                    (DISTRACT_HARD_LEFT_X,  (0,0,255)),
                    (DISTRACT_HARD_RIGHT_X, (0,0,255))
                ]:
                    x = int(x_norm_line*frame_driver.shape[1])
                    cv2.line(frame_driver, (x, 0), (x, frame_driver.shape[0]), color, 1)
                cv2.circle(frame_driver, (x_px, 20), 6, (255,255,0), -1)
                cv2.putText(frame_driver, f"EAR:{ear_smooth:.2f}  nose_x:{x_norm:.2f}",
                            (10, frame_driver.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)
            else:
                driver_state = "Distracted-Hard"
                if (now - last_distract_alert_time) >= ALERT_COOLDOWN_DISTRACT:
                    speak_alert("Warning. Driver not detected. Keep eyes on the road.")
                    last_distract_alert_time = now

        except Exception as e:
            if DEBUG: print("[Driver] error:", e)

        if driver_state == "Attentive" and prev_driver_state != "Attentive":
            last_distract_alert_time = 0.0
            last_drowsy_alert_time   = 0.0
        prev_driver_state = driver_state

        color = (0, 255, 0)
        if driver_state == "Distracted-Soft": color = (0, 255, 255)
        if driver_state == "Distracted-Hard": color = (0, 165, 255)
        if driver_state == "Drowsy":          color = (0, 0, 255)
        cv2.putText(frame_driver, f"Driver: {driver_state}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        with yolo_lock:  yolo_pair  = yolo_result
        with depth_lock: depth_pair = depth_map

        if yolo_pair is not None:
            yres, _ = yolo_pair
            if yres.boxes is not None:
                for b in yres.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    conf = float(b.conf[0])
                    cls_id = int(b.cls[0])
                    label = yres.names[cls_id] if hasattr(yres, "names") else str(cls_id)

                    cv2.rectangle(frame_road, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    dist, ttc = None, None
                    if depth_pair is not None:
                        depth_np, _ = depth_pair
                        if depth_np.shape[:2] != frame_road.shape[:2]:
                            depth_resized = cv2.resize(
                                depth_np, (frame_road.shape[1], frame_road.shape[0]),
                                interpolation=cv2.INTER_CUBIC
                            )
                        else:
                            depth_resized = depth_np
                        dist, ttc = estimate_distance_and_ttc((x1, y1, x2, y2), depth_resized)

                    label_text = f"{label} {conf:.2f}"
                    if DRAW_DEPTH_TEXT and (dist is not None and ttc is not None):
                        label_text += f" | d={dist:.2f} TTC={ttc:.1f}s"
                    cv2.putText(frame_road, label_text, (x1, max(15, y1-6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        cv2.imshow("IVAS - Road", frame_road)
        cv2.imshow("IVAS - Driver", frame_driver)
        pump_tts_engine()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    pass
finally:
    stop_event.set()
    time.sleep(0.2)
    try:
        engine.endLoop()
    except Exception:
        pass
    cv2.destroyAllWindows()
    print("System stopped.")
