# Intelligent Vehicle Assistance System (IVAS)

This project implements a real-time safety monitoring system for drivers, combining face monitoring, object detection, depth estimation, and voice alerts. It is designed to assist drivers by detecting drowsiness, distraction, and road hazards using computer vision and AI models.

---

## Overview

The system performs the following key functions:

- Driver facial landmark tracking using MediaPipe FaceMesh
- Drowsiness detection using the Eye Aspect Ratio (EAR)
- Distraction detection based on gaze direction
- Road-object detection using YOLOv8
- Distance and Time-To-Collision (TTC) estimation using the MiDaS depth model
- Real-time text-to-speech alerts
- Parallel multithreaded camera, inference, and alert processing

---

## Flowchart

```
 ┌──────────────────────────┐
 │ Start System             │
 └───────────┬──────────────┘
             │
             ▼
 ┌──────────────────────────┐
 │ Initialize Cameras       │
 └───────────┬──────────────┘
             │
             ▼
 ┌──────────────────────────┐
 │ Capture Driver Frame     │
 └───────────┬──────────────┘
             │
             ▼
 ┌──────────────────────────────────────────┐
 │ Detect Face Landmarks (MediaPipe)        │
 └───────────┬──────────────────────────────┘
             │
             │ Face Detected? ────────────── No ──────► Alert: Driver Missing
             │
             ▼ Yes
 ┌──────────────────────────┐
 │ Compute EAR + Gaze       │
 └───────────┬──────────────┘
             │
             │ Drowsy/Distraction?
             │
             ├──── Yes ──────────────► Trigger Voice Alert
             │
             ▼ No
 ┌──────────────────────────┐
 │ Capture Road Frame       │
 └───────────┬──────────────┘
             │
             ▼
 ┌──────────────────────────┐
 │ YOLO Object Detection    │
 └───────────┬──────────────┘
             │
             ▼
 ┌──────────────────────────────────────────┐
 │ Depth Estimation (MiDaS) + TTC           │
 └───────────┬──────────────────────────────┘
             │
             ▼
 ┌──────────────────────────┐
 │ Display Results          │
 └───────────┬──────────────┘
             │
             ▼
 ┌──────────────────────────┐
 │ User Quit?               │
 └───────┬─────────┬────────┘
         │         │
       Yes        No
         │         │
         ▼         │
 ┌──────────────────────────┐
 │ Shutdown + Cleanup       │
 └──────────────────────────┘

```

---

## Technologies Used

- Python 3.8+
- OpenCV
- MediaPipe FaceMesh
- YOLOv8 (Ultralytics)
- MiDaS (Intel-ISL)
- PyTorch
- pyttsx3 (Offline TTS)
- Multi-threading, Queues, Locks

---

## Features

| Module | Description |
|--------|------------|
| Driver Face Monitoring | Detects eye openness and gaze direction |
| Drowsiness Detection | Uses EAR threshold and timed logic |
| Distraction Detection | Detects gaze deviation from center |
| Object Detection | Runs YOLOv8 inference on the road camera |
| Distance Estimation | Uses MiDaS depth data for pixel-based distance |
| TTC Calculation | Computes predicted collision time |
| Voice Alerts | Alerts trigger using queued TTS system |
| Multithreading | Ensures smooth real-time processing |

---

## Installation

```
pip install opencv-python mediapipe ultralytics torch pyttsx3 numpy
```

---

## Running

```
python main.py
```

Press `Q` to exit.

---



