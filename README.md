# 🖐️ Real-Time Hand Gesture Control System

An Iron Man-style HUD hand gesture control system using Python, OpenCV, and MediaPipe.

![Python](https://img.shields.io/badge/Python-3.8+-blue) ![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green) ![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-orange)

---

## ✨ Features

| Gesture | Action |
|---------|--------|
| ☝️ Index Finger (Point) | Move mouse cursor |
| 🤏 Thumb + Index Pinch | Left click |
| ✌️ Two Fingers Up | Scroll up/down |
| 🖐️ Open Palm | Increase volume |
| ✊ Fist | Play/Pause media |

### Additional Features
- **Iron Man HUD Overlay** — Animated reticle, scan lines, floating particles, corner brackets
- **Smooth Cursor** — Interpolated movement to eliminate jitter
- **Real-time FPS Counter** — Performance monitoring on screen
- **Dark Theme UI** — Minimal, futuristic interface
- **Safety** — Press `ESC` to exit instantly

---

## 🚀 Setup Instructions

### 1. Prerequisites
- Python 3.8 or higher
- A working webcam
- Windows OS (for volume control via `pycaw`)

### 2. Install Dependencies

```bash
pip install opencv-python mediapipe pyautogui pycaw comtypes numpy
```

### 3. Run the Application

```bash
cd hand_gesture_control
python gesture_control.py
```

### 4. Exit
Press **ESC** at any time to safely close the program.

---

## 🏗️ Architecture

The code uses a **modular class-based structure** in a single file:

```
gesture_control.py
├── HandTracker        — MediaPipe hand detection & landmark extraction
├── GestureRecognizer  — Finger state analysis & gesture classification
├── SystemController   — Mouse, scroll, volume, media control via PyAutoGUI/pycaw
├── HUDRenderer        — Iron Man-style animated overlay (reticle, particles, panels)
└── GestureControlApp  — Main loop tying all modules together
```

---

## 🎮 Controls

| Key | Action |
|-----|--------|
| `ESC` | Exit the program |
| Move cursor to screen corner | PyAutoGUI failsafe (emergency stop) |

---

## ⚠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| Webcam not detected | Check camera permissions, try different camera index in code |
| Laggy cursor | Reduce webcam resolution or increase smoothing factor |
| Volume control not working | Ensure `pycaw` is installed (Windows only) |
| Click too sensitive | Increase `click_cooldown` in `SystemController` |
| Gestures not recognized | Ensure good lighting and hand is fully visible |

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `opencv-python` | Webcam capture & image processing |
| `mediapipe` | Hand landmark detection (21 points) |
| `pyautogui` | Mouse/keyboard control |
| `pycaw` | Windows audio volume control |
| `comtypes` | COM interface for audio APIs |
| `numpy` | Numerical operations & interpolation |
