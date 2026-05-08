import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from collections import deque
import time
import winsound
import threading

# --- CONFIGURATION & AI PARAMETERS ---
# Standard indices for dlib's 68-point facial landmark map
(rStart, rEnd) = (36, 42)  # Right Eye
(lStart, lEnd) = (42, 48)  # Left Eye
(mStart, mEnd) = (48, 68)  # Mouth/Lips

PERCLOS_WINDOW = 120  # Number of frames to monitor
PERCLOS_THRESH = 0.20  # Percentage of closure required to trigger drowsiness alert
MAR_THRESH = 0.5  # Mouth Aspect Ratio threshold for yawn detection

# UI Design Palette (BGR format)
COLOR_NET = (0, 255, 0)  # Green: All systems normal
COLOR_ALARM = (0, 0, 255)  # Red: Active alert
COLOR_DASH = (30, 30, 30)  # Dark Grey: Dashboard background
COLOR_TEXT = (255, 255, 255)  # White: Primary text
COLOR_STANDBY = (0, 255, 255)  # Yellow: Searching/Calibrating

# Global State Buffers
eye_history = deque(maxlen=PERCLOS_WINDOW)  # Tracks "Closed" (1) vs "Open" (0) states
alarm_event = threading.Event()  # A thread-safe signal switch
alarm_type = "drowsy"  # Determines sound frequency


def alarm_worker():
    """
    Background worker that monitors the 'alarm_event'.
    This prevents 'winsound.Beep' (a blocking function) from causing frame drops.
    """
    while True:
        if alarm_event.is_set():
            # Higher pitch for sleep, lower pitch for yawning
            winsound.Beep(2500 if alarm_type == "drowsy" else 800, 200)
            time.sleep(0.05)
        else:
            alarm_event.wait(timeout=0.1)


# Start the audio thread in the background immediately
threading.Thread(target=alarm_worker, daemon=True).start()


def calculate_ear(eye):
    """
    Calculates the Eye Aspect Ratio.
    Higher values = Open eye; Lower values = Closed eye.
    """
    v1 = dist.euclidean(eye[1], eye[5])
    v2 = dist.euclidean(eye[2], eye[4])
    h = dist.euclidean(eye[0], eye[3])
    # 1e-6 is a safety epsilon to prevent division by zero errors
    return (v1 + v2) / (2.0 * h + 1e-6)


def calculate_mar(mouth):
    """Calculates Mouth Aspect Ratio to detect yawning."""
    v = dist.euclidean(mouth[13], mouth[19])
    h = dist.euclidean(mouth[12], mouth[16])
    return v / (h + 1e-6)


# Load the AI models
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
cap = cv2.VideoCapture(0)

# --- PHASE 1: AUTO-CALIBRATION ---
# Dynamically adapts the AI to the user's eye shape
print("[INFO] Starting Calibration. Look at camera with eyes open.")
calib_data = []
calibration_start = time.time()

while time.time() - calibration_start < 5:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        coords = np.array([[p.x, p.y] for p in shape.parts()])
        ear = (calculate_ear(coords[lStart:lEnd]) + calculate_ear(coords[rStart:rEnd])) / 2.0
        calib_data.append(ear)

    # Calibration Visuals
    cv2.putText(frame, "CALIBRATING - EYES OPEN", (50, 50), cv2.FONT_HERSHEY_DUPLEX, 0.7, COLOR_STANDBY, 2)
    progress = int(((time.time() - calibration_start) / 5) * 400)
    cv2.rectangle(frame, (50, 70), (450, 85), (50, 50, 50), -1)
    cv2.rectangle(frame, (50, 70), (50 + progress, 85), COLOR_NET, -1)

    cv2.imshow("Driver AI Telemetry", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# Dynamic Threshold: The AI triggers at 80% of your average 'Open' state
EYE_AR_THRESH = np.mean(calib_data) * 0.80 if calib_data else 0.22

# --- PHASE 2: REAL-TIME MONITORING ---
while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    overlay = frame.copy()
    h, w, _ = frame.shape
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    # Frame-Level Defaults (Ensures the dashboard doesn't crash if no face is seen)
    any_alert = False
    current_ear = 0
    perclos = 0
    status_color = COLOR_NET
    status_txt = "SYSTEM READY"

    # Draw the dashboard sidebar on the overlay layer
    cv2.rectangle(overlay, (0, 0), (220, h), COLOR_DASH, -1)

    if len(rects) == 0:
        status_txt = "NO FACE DETECTED"
        status_color = COLOR_STANDBY
    else:
        for rect in rects:
            shape = predictor(gray, rect)
            coords = np.array([[p.x, p.y] for p in shape.parts()])

            # Feature Extraction
            current_ear = (calculate_ear(coords[lStart:lEnd]) + calculate_ear(coords[rStart:rEnd])) / 2.0
            mar = calculate_mar(coords[mStart:mEnd])

            # Temporal Intelligence: PERCLOS (Percentage of Eye Closure)
            # This filters out regular blinks from true drowsiness
            eye_history.append(1 if current_ear < EYE_AR_THRESH else 0)
            perclos = sum(eye_history) / len(eye_history)

            # Alert Logic
            if perclos > PERCLOS_THRESH or mar > MAR_THRESH:
                any_alert = True
                status_color = COLOR_ALARM
                status_txt = "!!! WARNING !!!"
                alarm_type = "drowsy" if perclos > PERCLOS_THRESH else "yawn"
                alarm_event.set()

            # Drawing the Geometric Face Mesh (AR Overlay)
            cv2.polylines(frame, [coords[rStart:rEnd]], True, status_color, 1)
            cv2.polylines(frame, [coords[lStart:lEnd]], True, status_color, 1)
            cv2.polylines(frame, [coords[mStart:mEnd]], True, (255, 255, 0), 1)

    if not any_alert: alarm_event.clear()

    # Apply Alpha Blending to merge the UI with the live video
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    cv2.putText(frame, "AI DRIVER MONITOR", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.6, COLOR_TEXT, 1)

    # Visual Drowsiness Bar
    cv2.putText(frame, f"DROWSINESS: {perclos:.0%}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT, 1)
    cv2.rectangle(frame, (20, 110), (200, 125), (50, 50, 50), -1)
    bar_width = int(perclos * 180)
    cv2.rectangle(frame, (20, 110), (20 + bar_width, 125), status_color, -1)

    # Data Dashboard Text
    cv2.putText(frame, f"EAR VALUE: {current_ear:.2f}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_TEXT, 1)
    cv2.putText(frame, f"THRESHOLD: {EYE_AR_THRESH:.2f}", (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.putText(frame, status_txt, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

    cv2.imshow("Driver AI Telemetry", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()