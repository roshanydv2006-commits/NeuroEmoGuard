import cv2
import numpy as np
from deepface import DeepFace
import time
from collections import deque

# ================= CONFIG =================
WINDOW_DURATION = 30        # seconds
MOTION_THRESHOLD = 5        # low activity threshold
SLOUCH_Y_RATIO = 0.65       # face vertical ratio for slouching

# ================= BUFFERS =================
emotion_buffer = deque()
motion_buffer = deque()
posture_buffer = deque()

prev_gray = None

# ================= VIDEO =================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("\n--- Multimodal Depression Analysis Started ---")
print("Press Q to stop recording and analyze\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ------------ MOTION ENERGY (ACTIVITY) ------------
    motion_energy = 0
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)
        motion_energy = int(np.sum(diff) / 1e6)
    prev_gray = gray

    # ------------ FACIAL EMOTION ----------------------
    try:
        result = DeepFace.analyze(
            frame,
            actions=["emotion"],
            enforce_detection=False
        )
        emotion = result[0]["dominant_emotion"]
    except:
        emotion = "unknown"
        result = None

    # ------------ POSTURE (FACE POSITION BASED) -------
    posture = "Normal"
    if result and "region" in result[0]:
        face = result[0]["region"]
        face_center_y = face["y"] + face["h"] / 2

        if face_center_y > SLOUCH_Y_RATIO * frame.shape[0]:
            posture = "Slouched"

    # ------------ TEMPORAL STORAGE --------------------
    current_time = time.time()
    emotion_buffer.append((current_time, emotion))
    motion_buffer.append((current_time, motion_energy))
    posture_buffer.append((current_time, posture))

    # Remove old data beyond time window
    while emotion_buffer and current_time - emotion_buffer[0][0] > WINDOW_DURATION:
        emotion_buffer.popleft()
        motion_buffer.popleft()
        posture_buffer.popleft()

    # ------------ DISPLAY -----------------------------
    cv2.putText(
        frame,
        f"Emotion: {emotion}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Motion Energy: {motion_energy}",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        f"Posture: {posture}",
        (30, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.imshow("Multimodal Depression Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= TEMPORAL ANALYSIS =================
emotions = [e for _, e in emotion_buffer if e != "unknown"]
motions = [m for _, m in motion_buffer]
postures = [p for _, p in posture_buffer]

dominant_emotion = max(set(emotions), key=emotions.count) if emotions else "unknown"
avg_motion = np.mean(motions) if motions else 0
slouch_ratio = postures.count("Slouched") / len(postures) if postures else 0

# ================= RISK SCORING ======================
risk_score = 0
reasons = []

if dominant_emotion in ["sad", "neutral"]:
    risk_score += 2
    reasons.append("Sustained sad/neutral emotion")

if avg_motion < MOTION_THRESHOLD:
    risk_score += 2
    reasons.append("Low motion activity (psychomotor slowing)")

if slouch_ratio > 0.5:
    risk_score += 1
    reasons.append("Frequent slouched posture")

# ================= FINAL OUTPUT ======================
print("\n--- TEMPORAL ANALYSIS SUMMARY (Last 30 sec) ---")
print(f"Dominant Emotion      : {dominant_emotion}")
print(f"Average Motion Energy : {avg_motion:.2f}")
print(f"Slouched Posture Rate : {slouch_ratio * 100:.1f}%")

if risk_score <= 2:
    risk = "LOW"
elif risk_score <= 4:
    risk = "MEDIUM"
else:
    risk = "HIGH"

print("\n--- DEPRESSION RISK ASSESSMENT ---")
print(f"Risk Level: {risk}")
print("Reasons:")
for r in reasons:
    print(f"- {r}")
