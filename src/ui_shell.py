import time
import collections
import cv2
import numpy as np
import threading
import plyer
import pyttsx3
from src import anomaly_detection

# ──────────────────────────────────────────────────────────────────────────────
# GLOBAL STATE
# ──────────────────────────────────────────────────────────────────────────────

session_start_time = time.time()
frame_counter = 0

# Alert Cooldowns and State
last_fatigue_alert_time = 0.0
last_yawn_alert_time    = 0.0
last_eyes_closed_alert_time = 0.0

FATIGUE_COOLDOWN_SECONDS     = 300
YAWN_COOLDOWN_SECONDS        = 120
EYES_CLOSED_COOLDOWN_SECONDS = 180

alert_lock = threading.Lock()
calibration_done = False

# ──────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────

def get_text_size(text, font, scale, thickness):
    size, _ = cv2.getTextSize(text, font, scale, thickness)
    return size

def draw_text_centered(canvas, text, center_x, center_y, font, scale, color, thickness):
    tw, th = get_text_size(text, font, scale, thickness)
    origin_x = int(center_x - tw / 2)
    origin_y = int(center_y + th / 2)
    cv2.putText(canvas, text, (origin_x, origin_y), font, scale, color, thickness, cv2.LINE_AA)

# ──────────────────────────────────────────────────────────────────────────────
# ALERT DISPATCH SYSTEM
# ──────────────────────────────────────────────────────────────────────────────

def speak_alert(alert_type):
    engine = pyttsx3.init()
    engine.setProperty('rate', 140)
    engine.setProperty('volume', 0.85)
    engine.setProperty('voice', 'gmw/en-gb-x-rp')

    if alert_type == "fatigue":
        text = (
            "Hey. NeuralFocus here. "
            "You have been showing signs of fatigue for a while. "
            "Please take a five minute break, "
            "look away from your screen, "
            "and rest your eyes. You will feel better for it."
        )
    elif alert_type == "eyes_closed":
        text = (
            "Hey. Are you feeling sleepy? "
            "Your eyes have been closed for a while. "
            "Maybe it is time for a short break. "
            "Even five minutes away from the screen can help."
        )
    else:
        print(f"speak_alert: unknown alert_type '{alert_type}' — skipping")
        engine.stop()
        return

    engine.say(text)
    engine.runAndWait()
    engine.stop()

def dispatch_alert(alert_type):
    if alert_type == "fatigue":
        plyer.notification.notify(
            title="NeuralFocus - Take a Break",
            message="Sustained fatigue detected. Rest your eyes for at least 5 minutes.",
            app_name="NeuralFocus",
            timeout=10
        )
        audio_thread = threading.Thread(target=speak_alert, args=("fatigue",), daemon=True)
        audio_thread.start()
        print("Alert dispatched: fatigue (notification + audio)")

# ──────────────────────────────────────────────────────────────────────────────
# CALLBACK IMPLEMENTATION
# ──────────────────────────────────────────────────────────────────────────────

def on_frame_received(event_dict, frame):
    global frame_counter, calibration_done
    global last_fatigue_alert_time, last_yawn_alert_time, last_eyes_closed_alert_time
    
    frame_counter += 1

    # ── 1. Calibration Screen ───────────────────────────────────────────────
    if event_dict is None:
        if calibration_done: return # Safety
        
        canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        if frame is not None:
            webcam_resized = cv2.resize(frame, (854, 720))
            canvas[0:720, 0:854] = webcam_resized
        
        overlay = canvas[0:720, 0:854].copy()
        cv2.rectangle(overlay, (0, 0), (854, 720), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, canvas[0:720, 0:854], 0.55, 0, canvas[0:720, 0:854])
        
        elapsed = time.time() - session_start_time
        rem = max(0, int(60.0 - elapsed))
        
        draw_text_centered(canvas, "CALIBRATING", 427, 320, cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
        draw_text_centered(canvas, f"{rem}s remaining", 427, 365, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (140, 140, 140), 1)
        draw_text_centered(canvas, "Sit upright - Eyes open - Mouth closed", 427, 400, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1)

        cv2.rectangle(canvas, (854, 0), (1280, 720), (18, 18, 18), -1)
        draw_text_centered(canvas, "Waiting for calibration...", 854 + 213, 360, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("NeuralFocus Dashboard", canvas)
        cv2.waitKey(1)
        return

    # ── 2. Transition to Headless Mode ──────────────────────────────────────
    if not calibration_done:
        print("\n[NeuralFocus] Calibration complete! Closing dashboard.")
        print("[NeuralFocus] Monitoring is now running behind the scenes.")
        print("[NeuralFocus] Press Ctrl+C in this terminal to stop the assist.\n")
        cv2.destroyAllWindows()
        calibration_done = True

    # ── 3. Live Monitoring Logic ─────────────────────────────────────────────
    status = event_dict.get("status", "CLEAR")

    if status == "FATIGUE" or status == "FATIGUE_SUSTAINED":
        now = time.time()
        with alert_lock:
            cooldown_passed = (now - last_fatigue_alert_time) > FATIGUE_COOLDOWN_SECONDS
        if cooldown_passed:
            with alert_lock:
                last_fatigue_alert_time = now
            dispatch_alert("fatigue")

    elif status == "YAWN":
        now = time.time()
        with alert_lock:
            time_since_last = now - last_yawn_alert_time
            cooldown_passed = time_since_last > YAWN_COOLDOWN_SECONDS
            
        if cooldown_passed:
            with alert_lock:
                last_yawn_alert_time = now

            plyer.notification.notify(
                title="NeuralFocus - Feeling Tired?",
                message="A yawn was detected. Consider some water or a short stretch.",
                app_name="NeuralFocus",
                timeout=6
            )
            print("Alert dispatched: yawn (notification only - no audio)")

    closure_frames = event_dict.get("closure_frames", 0)
    if closure_frames >= 150:
        now = time.time()
        with alert_lock:
            time_since_last = now - last_eyes_closed_alert_time
            cooldown_passed = time_since_last > EYES_CLOSED_COOLDOWN_SECONDS

        if cooldown_passed:
            with alert_lock:
                last_eyes_closed_alert_time = now

            plyer.notification.notify(
                title="NeuralFocus - Still There?",
                message="Your eyes have been closed for over 10 seconds. Time for a proper break.",
                app_name="NeuralFocus",
                timeout=10
            )

            audio_thread = threading.Thread(
                target=speak_alert,
                args=("eyes_closed",),
                daemon=True
            )
            audio_thread.start()
            print("Alert dispatched: eyes_closed (notification + audio)")

# ──────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting NeuralFocus Assist...")
    anomaly_detection.register_ui_callback(on_frame_received)
    
    try:
        anomaly_detection.run()
    except KeyboardInterrupt:
        print("\nNeuralFocus Assist stopped by user.")
        cv2.destroyAllWindows()
