"""
Real-Time Hand Gesture Control System
======================================
Iron Man-style HUD with hand tracking, gesture recognition, and system control.

Controls:
  - Index finger    -> Move mouse cursor
  - Thumb + Index   -> Left click
  - Two fingers up  -> Scroll
  - Open palm       -> Volume up
  - Fist            -> Pause/Play media
  - ESC             -> Exit program

Requirements: pip install opencv-python mediapipe pyautogui pycaw comtypes numpy
Model file:   hand_landmarker.task (auto-downloaded if missing)
"""

import cv2
import numpy as np
import mediapipe as mp
import pyautogui
import time
import math
import sys
import os
from collections import deque
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarkerResult,
    HandLandmarksConnections,
    RunningMode,
)

# Safety: PyAutoGUI failsafe
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


# ============================================================
# MODULE 1: Hand Tracker (MediaPipe Tasks API)
# ============================================================
class HandTracker:
    """Handles MediaPipe hand detection and landmark extraction."""

    def __init__(self, model_path=MODEL_PATH, max_hands=1, detection_conf=0.2, tracking_conf=0.2):
        self.hand_detected = False
        self.landmarks = None

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_hand_presence_confidence=tracking_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self._t0 = time.time()          # wall-clock reference
        self._last_ts = 0               # last sent timestamp (ms) — ensures monotonic

    def process(self, frame):
        """Detect hand in a 50%-scaled frame with contrast enhancement."""
        h, w, _ = frame.shape
        # 50% scale: 1280×720 → 640×360 — 4× detail vs original 320×240, half CPU vs full res
        small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        # Mild contrast boost: helps in dim / distant conditions
        small = cv2.convertScaleAbs(small, alpha=1.3, beta=15)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Monotonically increasing timestamp (ms) — MediaPipe VIDEO mode requires this
        ts = int((time.time() - self._t0) * 1000)
        ts = max(ts, self._last_ts + 1)   # guard: never repeat or go backward
        self._last_ts = ts
        result = self.landmarker.detect_for_video(mp_image, ts)

        if result.hand_landmarks:
            self.hand_detected = True
            self.landmarks = result.hand_landmarks[0]
        else:
            self.hand_detected = False
            self.landmarks = None

    def get_landmark_pos(self, frame, landmark_id):
        if not self.landmarks:
            return None
        h, w, _ = frame.shape
        lm = self.landmarks[landmark_id]
        return int(lm.x * w), int(lm.y * h)

    def get_all_positions(self, frame):
        if not self.landmarks:
            return {}
        h, w, _ = frame.shape
        positions = {}
        for idx, lm in enumerate(self.landmarks):
            positions[idx] = (int(lm.x * w), int(lm.y * h))
        return positions

    def draw_landmarks(self, frame):
        """Draw hand landmarks and connections on frame."""
        if not self.landmarks:
            return
        h, w, _ = frame.shape
        positions = self.get_all_positions(frame)

        # Draw connections
        for connection in HandLandmarksConnections.HAND_CONNECTIONS:
            start_idx = connection.start
            end_idx = connection.end
            if start_idx in positions and end_idx in positions:
                cv2.line(frame, positions[start_idx], positions[end_idx], (0, 255, 200), 2, cv2.LINE_AA)

        # Draw landmarks
        for idx, pos in positions.items():
            cv2.circle(frame, pos, 4, (0, 200, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, pos, 6, (0, 150, 200), 1, cv2.LINE_AA)

    def close(self):
        self.landmarker.close()


# ============================================================
# MODULE 2: Gesture Recognizer
# ============================================================
class GestureRecognizer:
    """
    Hysteresis-based gesture recognizer with per-gesture stability.

    Each gesture needs its own CONFIRM_FRAMES of consecutive raw detections
    before becoming active. Unknown/NoHand need many frames so a brief
    detection dropout never disrupts an ongoing gesture.
    """

    FINGER_TIPS = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
    FINGER_PIPS = [6, 10, 14, 18]
    FINGER_MCPS = [5, 9, 13, 17]   # Base knuckles

    # Frames a raw gesture must persist consecutively before it becomes active.
    # Low  = fast/responsive. High = stable/deliberate.
    # "Unknown" and "No Hand" are very high so they never disrupt active gestures.
    CONFIRM_FRAMES = {
        "Point":       2,
        "Scroll":      2,
        "Pinch Click": 2,
        "Open Palm":   3,
        "Fist":        3,
        "Unknown":     9,   # needs 9 consecutive frames → ~270ms — nearly invisible
        "No Hand":     12,  # needs 12 consecutive frames → ~400ms — never flickers
    }

    def __init__(self):
        self.current_gesture = "No Hand"
        self.candidate   = "No Hand"   # gesture being built up
        self.candidate_frames = 0      # consecutive frames of candidate

    # ----------------------------------------------------------
    def _fingers_up(self, pos):
        """Returns [thumb, index, middle, ring, pinky] booleans."""
        if not pos or 0 not in pos:
            return [False] * 5
        fingers = []

        # Thumb — horizontal extension relative to hand orientation
        if 4 in pos and 3 in pos and 5 in pos and 0 in pos:
            wrist_x  = pos[0][0]
            hand_dir = 1 if pos[5][0] > wrist_x else -1
            fingers.append((pos[4][0] - pos[3][0]) * hand_dir > 8)
        else:
            fingers.append(False)

        # Other fingers — tip must be above PIP by a lenient margin
        for tip, pip_id, mcp_id in zip(self.FINGER_TIPS, self.FINGER_PIPS, self.FINGER_MCPS):
            if tip in pos and pip_id in pos and mcp_id in pos:
                finger_len = abs(pos[mcp_id][1] - pos[tip][1])
                margin = max(5, finger_len * 0.10)  # lenient: 10% of finger length
                fingers.append(pos[tip][1] < pos[pip_id][1] - margin)
            else:
                fingers.append(False)
        return fingers

    def _distance(self, p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _hand_size(self, positions):
        if 0 in positions and 9 in positions:
            return self._distance(positions[0], positions[9])
        return 150

    # ----------------------------------------------------------
    def _classify(self, positions):
        """Raw classification — no stability applied."""
        if not positions:
            return "No Hand"

        fingers = self._fingers_up(positions)
        thumb, index, middle, ring, pinky = fingers
        num_up  = sum(fingers)
        hand_sz = self._hand_size(positions)

        # Priority 1 — Pinch (highest: avoids masking by other gesture rules)
        if 4 in positions and 8 in positions:
            d = self._distance(positions[4], positions[8])
            if d < hand_sz * 0.28 and not middle and not ring:
                return "Pinch Click"

        # Priority 2 — Fist
        if num_up == 0 or (num_up == 1 and thumb and not index):
            return "Fist"

        # Priority 3 — Point (index only)
        if index and not middle and not ring and not pinky:
            return "Point"

        # Priority 4 — Scroll (index + middle, others down)
        if index and middle and not ring and not pinky:
            return "Scroll"

        # Priority 5 — Open Palm (4-5 fingers)
        if num_up >= 4:
            return "Open Palm"

        return "Unknown"

    # ----------------------------------------------------------
    def recognize(self, positions):
        """Return the stable current gesture after applying hysteresis."""
        raw = self._classify(positions)

        if raw == self.current_gesture:
            # Reinforce current gesture — reset candidate
            self.candidate       = raw
            self.candidate_frames = 0
            return self.current_gesture

        # Track how long the candidate has been different
        if raw == self.candidate:
            self.candidate_frames += 1
        else:
            self.candidate       = raw
            self.candidate_frames = 1

        # Switch only when candidate has held for the required frames
        needed = self.CONFIRM_FRAMES.get(self.candidate, 3)
        if self.candidate_frames >= needed:
            self.current_gesture  = self.candidate
            self.candidate_frames = 0

        return self.current_gesture


# ============================================================
# MODULE 3: System Controller
# ============================================================
class SystemController:
    """Controls mouse, volume, and media using OS APIs."""

    def __init__(self, screen_w, screen_h, cam_w, cam_h):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.cam_w = cam_w
        self.cam_h = cam_h
        # Smoothing
        self.prev_x = 0
        self.prev_y = 0
        self.smoothing = 0.35
        # Click cooldown
        self.last_click_time = 0
        self.click_cooldown = 0.5
        # Scroll state
        self.last_scroll_y = None
        self.scroll_smooth_y = None  # EMA-smoothed Y to kill jitter
        self.scroll_momentum = 0.0   # velocity EMA — gives speed-proportional, coasting scroll
        self.scroll_acc = 0.0        # fractional accumulator
        # Media cooldown
        self.last_media_time = 0
        self.media_cooldown = 1.0
        # Volume call rate-limiter — prevents spamming the COM interface every frame
        self.last_volume_time = 0
        self.volume_cooldown_s = 0.04  # max ~25 calls/sec
        # Volume
        self.volume_interface = None
        self._init_volume()

    def _init_volume(self):
        try:
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            self.volume_interface = cast(interface, POINTER(IAudioEndpointVolume))
        except Exception:
            self.volume_interface = None

    def move_mouse(self, finger_pos):
        if not finger_pos:
            return
        x, y = finger_pos
        margin = 20  # small margin = full frame usable = wider gesture range
        mapped_x = np.interp(x, [margin, self.cam_w - margin], [0, self.screen_w])
        mapped_y = np.interp(y, [margin, self.cam_h - margin], [0, self.screen_h])
        # Smooth with interpolation
        smooth_x = self.prev_x + (mapped_x - self.prev_x) * self.smoothing
        smooth_y = self.prev_y + (mapped_y - self.prev_y) * self.smoothing
        self.prev_x, self.prev_y = smooth_x, smooth_y
        try:
            pyautogui.moveTo(int(smooth_x), int(smooth_y), _pause=False)
        except Exception:
            pass

    def left_click(self):
        now = time.time()
        if now - self.last_click_time > self.click_cooldown:
            self.last_click_time = now
            try:
                pyautogui.click(_pause=False)
            except Exception:
                pass
            return True
        return False

    def scroll(self, finger_pos):
        """Velocity + momentum scroll: faster hand = faster scroll, coasts on slow-down."""
        if not finger_pos:
            self.last_scroll_y = None
            self.scroll_smooth_y = None
            self.scroll_momentum = 0.0
            self.scroll_acc = 0.0
            return 0

        raw_y = float(finger_pos[1])

        # EMA to dampen landmark jitter
        if self.scroll_smooth_y is None:
            self.scroll_smooth_y = raw_y
            self.last_scroll_y = raw_y
            return 0
        # Higher EMA factor = more responsive to fast hand movement
        self.scroll_smooth_y += 0.75 * (raw_y - self.scroll_smooth_y)
        smooth_y = self.scroll_smooth_y

        if self.last_scroll_y is None:
            self.last_scroll_y = smooth_y
            return 0

        # Per-frame velocity: positive = hand moved up = scroll up
        velocity = self.last_scroll_y - smooth_y
        self.last_scroll_y = smooth_y  # always update — no stale reference

        # Dead zone: only kill true micro-jitter
        if abs(velocity) < 0.5:
            velocity = 0.0

        # Blend velocity into momentum (EMA) — fast build-up
        self.scroll_momentum += (velocity - self.scroll_momentum) * 0.55

        # Natural deceleration when hand is still
        if abs(velocity) < 0.5:
            self.scroll_momentum *= 0.72

        # Accumulate: momentum * sensitivity → scroll units
        # ~3-4 px/frame hand speed = 2+ units/frame  (strong & fast)
        self.scroll_acc += self.scroll_momentum * 0.6
        self.scroll_acc = max(-15.0, min(15.0, self.scroll_acc))  # clamp: prevent runaway

        fired = int(self.scroll_acc)
        if fired != 0:
            self.scroll_acc -= fired
            try:
                pyautogui.scroll(fired, _pause=False)
            except Exception:
                pass
            return fired

        return 0

    def change_volume(self, direction=1):
        # Rate-limit COM calls to avoid blocking the main loop
        now = time.time()
        if now - self.last_volume_time < self.volume_cooldown_s:
            return -1
        self.last_volume_time = now
        if self.volume_interface:
            try:
                current = self.volume_interface.GetMasterVolumeLevelScalar()
                new_vol = min(1.0, max(0.0, current + 0.02 * direction))
                self.volume_interface.SetMasterVolumeLevelScalar(new_vol, None)
                return int(new_vol * 100)
            except Exception:
                pass
        return -1

    def media_toggle(self):
        now = time.time()
        if now - self.last_media_time > self.media_cooldown:
            self.last_media_time = now
            try:
                pyautogui.press('playpause', _pause=False)
            except Exception:
                pass
            return True
        return False


# ============================================================
# MODULE 4: HUD Renderer (Iron Man Style)
# ============================================================
class HUDRenderer:
    """Draws futuristic Iron Man-style HUD overlay."""

    # Color palette (BGR)
    CYAN = (255, 255, 0)
    CYAN_DIM = (180, 180, 0)
    CYAN_DARK = (100, 100, 0)
    ORANGE = (0, 140, 255)
    WHITE = (255, 255, 255)
    RED = (0, 0, 255)
    GREEN = (0, 255, 100)

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.frame_count = 0
        self.particles = []
        self._init_particles(30)
        # Gesture flash animation
        self.flash_alpha = 0
        self.last_action_gesture = ""
        self.flash_overlay = None   # lazily pre-allocated to avoid per-frame allocation

    def _init_particles(self, count):
        for _ in range(count):
            self.particles.append({
                'x': np.random.randint(0, self.w),
                'y': np.random.randint(0, self.h),
                'vx': np.random.uniform(-0.5, 0.5),
                'vy': np.random.uniform(-0.5, 0.5),
                'r': np.random.randint(1, 3),
            })

    def draw(self, frame, gesture, fps, hand_pos, positions, action_text=""):
        self.frame_count += 1
        overlay = frame.copy()

        self._draw_border(overlay)
        self._draw_particles(overlay)
        self._draw_corner_brackets(overlay)
        self._draw_scan_line(overlay)

        if hand_pos:
            self._draw_target_reticle(overlay, hand_pos)
            if positions:
                self._draw_hand_hud_connections(overlay, positions)

        # Flash animation on gesture trigger
        if action_text and action_text != self.last_action_gesture:
            self.flash_alpha = 40
            self.last_action_gesture = action_text
        if self.flash_alpha > 0:
            # Reuse pre-allocated overlay — no heap allocation per frame
            if self.flash_overlay is None or self.flash_overlay.shape != overlay.shape:
                self.flash_overlay = np.full_like(overlay, (200, 200, 0), dtype=np.uint8)
            cv2.addWeighted(self.flash_overlay, self.flash_alpha / 255.0, overlay, 1.0, 0, overlay)
            self.flash_alpha = max(0, self.flash_alpha - 3)

        self._draw_gesture_panel(overlay, gesture, action_text)
        self._draw_fps(overlay, fps)
        self._draw_status_bar(overlay, hand_pos is not None)

        # Blend overlay with original
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        return frame

    def _draw_border(self, frame):
        pts = np.array([
            [20, 10], [self.w - 20, 10],
            [self.w - 10, 20], [self.w - 10, self.h - 20],
            [self.w - 20, self.h - 10], [20, self.h - 10],
            [10, self.h - 20], [10, 20]
        ], np.int32)
        cv2.polylines(frame, [pts], True, self.CYAN_DARK, 1, cv2.LINE_AA)

    def _draw_corner_brackets(self, frame):
        s = 30
        corners = [
            (15, 15, 1, 1), (self.w - 15, 15, -1, 1),
            (15, self.h - 15, 1, -1), (self.w - 15, self.h - 15, -1, -1),
        ]
        for cx, cy, dx, dy in corners:
            cv2.line(frame, (cx, cy), (cx + s * dx, cy), self.CYAN, 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + s * dy), self.CYAN, 1, cv2.LINE_AA)

    def _draw_scan_line(self, frame):
        y = (self.frame_count * 3) % self.h
        cv2.line(frame, (0, y), (self.w, y), self.CYAN_DARK, 1, cv2.LINE_AA)

    def _draw_particles(self, frame):
        for p in self.particles:
            p['x'] = (p['x'] + p['vx']) % self.w
            p['y'] = (p['y'] + p['vy']) % self.h
            cv2.circle(frame, (int(p['x']), int(p['y'])), p['r'], self.CYAN_DARK, -1, cv2.LINE_AA)

    def _draw_target_reticle(self, frame, pos):
        x, y = pos
        t = self.frame_count * 0.1
        r1 = 30 + int(5 * math.sin(t))
        r2 = 50 + int(5 * math.cos(t))

        cv2.circle(frame, (x, y), r1, self.CYAN, 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), r2, self.CYAN_DIM, 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 4, self.ORANGE, -1, cv2.LINE_AA)

        # Crosshair lines
        gap = 12
        length = 25
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            start = (x + dx * gap, y + dy * gap)
            end = (x + dx * (gap + length), y + dy * (gap + length))
            cv2.line(frame, start, end, self.CYAN, 1, cv2.LINE_AA)

        # Rotating arcs
        for i in range(4):
            angle = int(self.frame_count * 2 + i * 90) % 360
            cv2.ellipse(frame, (x, y), (r2 + 10, r2 + 10), 0, angle, angle + 40, self.CYAN_DARK, 1, cv2.LINE_AA)

    def _draw_hand_hud_connections(self, frame, positions):
        """Draw additional HUD-style lines between palm landmarks."""
        connections = [(0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
        for a, b in connections:
            if a in positions and b in positions:
                cv2.line(frame, positions[a], positions[b], self.CYAN_DARK, 1, cv2.LINE_AA)
                # Small circles at joints
                mid_x = (positions[a][0] + positions[b][0]) // 2
                mid_y = (positions[a][1] + positions[b][1]) // 2
                cv2.circle(frame, (mid_x, mid_y), 2, self.CYAN, -1, cv2.LINE_AA)

    def _draw_gesture_panel(self, frame, gesture, action_text):
        panel_y = 25
        cv2.rectangle(frame, (20, panel_y), (280, panel_y + 70), (0, 0, 0), -1)
        cv2.rectangle(frame, (20, panel_y), (280, panel_y + 70), self.CYAN_DARK, 1, cv2.LINE_AA)
        # Small decorative line
        cv2.line(frame, (20, panel_y + 30), (280, panel_y + 30), self.CYAN_DARK, 1, cv2.LINE_AA)

        cv2.putText(frame, "GESTURE:", (30, panel_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.CYAN_DIM, 1, cv2.LINE_AA)
        color = self.GREEN if gesture not in ("No Hand", "Unknown") else self.ORANGE
        cv2.putText(frame, gesture.upper(), (120, panel_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        if action_text:
            cv2.putText(frame, "ACTION:", (30, panel_y + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.CYAN_DIM, 1, cv2.LINE_AA)
            cv2.putText(frame, action_text, (110, panel_y + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.WHITE, 1, cv2.LINE_AA)

    def _draw_fps(self, frame, fps):
        cv2.rectangle(frame, (self.w - 120, 25), (self.w - 20, 55), (0, 0, 0), -1)
        cv2.rectangle(frame, (self.w - 120, 25), (self.w - 20, 55), self.CYAN_DARK, 1, cv2.LINE_AA)
        fps_color = self.GREEN if fps > 20 else self.ORANGE if fps > 10 else self.RED
        cv2.putText(frame, f"FPS: {int(fps)}", (self.w - 110, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, fps_color, 1, cv2.LINE_AA)

    def _draw_status_bar(self, frame, hand_found):
        bar_y = self.h - 35
        cv2.rectangle(frame, (20, bar_y), (self.w - 20, bar_y + 25), (0, 0, 0), -1)
        cv2.rectangle(frame, (20, bar_y), (self.w - 20, bar_y + 25), self.CYAN_DARK, 1, cv2.LINE_AA)

        status = "TRACKING ACTIVE" if hand_found else "SCANNING..."
        color = self.GREEN if hand_found else self.RED
        # Blinking dot when scanning
        if not hand_found and (self.frame_count // 15) % 2 == 0:
            color_dot = (0, 0, 80)
        else:
            color_dot = color
        cv2.circle(frame, (35, bar_y + 13), 5, color_dot, -1, cv2.LINE_AA)
        cv2.putText(frame, status, (48, bar_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        hint = "ESC:Exit | Point:Mouse | Pinch:Click | V:Scroll | Palm:Vol | Fist:Play"
        cv2.putText(frame, hint, (220, bar_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, self.CYAN_DIM, 1, cv2.LINE_AA)


# ============================================================
# MODULE 5: Main Application
# ============================================================
class GestureControlApp:
    """Main application tying all modules together."""

    def __init__(self):
        self.cap = None
        self.cam_w = 1280
        self.cam_h = 720
        self.screen_w, self.screen_h = pyautogui.size()

        self.tracker = None
        self.recognizer = GestureRecognizer()
        self.controller = None
        self.hud = None

        # FPS tracking (smoothed)
        self.prev_time = time.time()
        self.fps = 0
        self.fps_history = deque(maxlen=10)  # O(1) append/discard vs list pop(0)
        # Grace period: keep scroll state alive for N frames after gesture briefly flickers
        self.scroll_grace = 0

    def _init_camera(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # DirectShow for faster init on Windows
        if not self.cap.isOpened():
            print("[ERROR] Cannot open webcam. Exiting.")
            sys.exit(1)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # MJPEG = less CPU
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam_w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_h)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer lag
        self.cam_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.cam_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _check_model(self):
        """Ensure the hand landmarker model file exists."""
        if not os.path.exists(MODEL_PATH):
            print(f"[ERROR] Model file not found: {MODEL_PATH}")
            print("Download it with:")
            print('  Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "hand_landmarker.task"')
            sys.exit(1)

    def _update_fps(self):
        current_time = time.time()
        dt = current_time - self.prev_time
        instant_fps = 1.0 / dt if dt > 0 else 0
        self.prev_time = current_time
        self.fps_history.append(instant_fps)  # deque auto-discards oldest
        self.fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0

    def run(self):
        print("=" * 50)
        print("  Hand Gesture Control System")
        print("  Press ESC to exit")
        print("=" * 50)

        self._check_model()
        self._init_camera()
        self.tracker = HandTracker(MODEL_PATH)
        self.controller = SystemController(self.screen_w, self.screen_h, self.cam_w, self.cam_h)
        self.hud = HUDRenderer(self.cam_w, self.cam_h)

        consecutive_failures = 0
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    consecutive_failures += 1
                    if consecutive_failures > 30:  # ~1 sec of failures → camera lost
                        print("[ERROR] Camera disconnected. Exiting.")
                        break
                    time.sleep(0.01)
                    continue
                consecutive_failures = 0

                # Mirror the frame for natural interaction
                frame = cv2.flip(frame, 1)

                # Process hand tracking
                self.tracker.process(frame)
                positions = self.tracker.get_all_positions(frame)

                # Recognize gesture
                gesture = self.recognizer.recognize(positions)
                action_text = ""

                # Grace period: scroll state survives up to 4 frames of gesture flicker
                # (critical for scroll DOWN — downward hand movement tilts fingers briefly)
                if gesture == "Scroll":
                    self.scroll_grace = 4
                elif self.scroll_grace > 0:
                    self.scroll_grace -= 1
                    gesture = "Scroll"  # treat as scroll during grace window
                else:
                    self.controller.last_scroll_y = None
                    self.controller.scroll_smooth_y = None
                    self.controller.scroll_momentum = 0.0
                    self.controller.scroll_acc = 0.0

                # Index finger position
                index_pos = self.tracker.get_landmark_pos(frame, 8) if self.tracker.hand_detected else None

                # Execute actions based on gesture
                if gesture == "Point":
                    self.controller.move_mouse(index_pos)
                    action_text = "Moving Cursor"
                    self.controller.last_scroll_y = None

                elif gesture == "Pinch Click":
                    if self.controller.left_click():
                        action_text = "CLICK!"
                    else:
                        action_text = "Click (cooldown)"

                elif gesture == "Scroll":
                    palm_pos = self.tracker.get_landmark_pos(frame, 9)  # Use palm center
                    delta = self.controller.scroll(palm_pos)
                    if delta != 0:
                        action_text = f"Scroll {'Down' if delta > 0 else 'Up'}"
                    else:
                        action_text = "Scroll Ready"

                elif gesture == "Open Palm":
                    vol = self.controller.change_volume(1)
                    action_text = f"Volume: {vol}%" if vol >= 0 else "Volume N/A"

                elif gesture == "Fist":
                    if self.controller.media_toggle():
                        action_text = "Play/Pause"
                    else:
                        action_text = "Media (cooldown)"

                elif gesture == "No Hand":
                    action_text = "Waiting for hand..."
                    self.controller.last_scroll_y = None

                # Draw hand landmarks
                self.tracker.draw_landmarks(frame)

                # Update FPS
                self._update_fps()

                # Draw HUD overlay
                palm_pos = self.tracker.get_landmark_pos(frame, 9) if self.tracker.hand_detected else None
                frame = self.hud.draw(frame, gesture, self.fps, palm_pos, positions, action_text)

                # Show window
                cv2.imshow("Gesture Control HUD", frame)

                # ESC to exit
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                # Exit if user closes the window with the X button
                try:
                    if cv2.getWindowProperty("Gesture Control HUD", cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    break

        except pyautogui.FailSafeException:
            # PyAutoGUI moves mouse to corner as emergency stop
            print("\n[INFO] Fail-safe triggered (mouse at screen corner). Exiting.")
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user.")
        finally:
            # Null-checked cleanup — safe even if init partially failed
            if self.tracker is not None:
                try:
                    self.tracker.close()
                except Exception:
                    pass
            if self.cap is not None:
                self.cap.release()
            cv2.destroyAllWindows()
            print("[INFO] Gesture Control System closed.")


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    app = GestureControlApp()
    app.run()
