import time
import sys
import threading
import plyer
import pyttsx3
import pystray
from PIL import Image, ImageDraw
from src import anomaly_detection

# ==============================================================================
# THREADING ARCHITECTURE & STATE
# ==============================================================================

stop_event                 = threading.Event()  # Signals camera loop to terminate cleanly
calibration_complete_event = threading.Event()  # Tracks if initial 60s baseline is done
alert_lock                 = threading.Lock()   # Prevents race conditions on alert timestamps
tray_lock                  = threading.Lock()   # Protects pystray icon updates from concurrent thread access

last_fatigue_alert_time     = 0.0
last_eyes_closed_alert_time = 0.0
last_yawn_alert_time        = 0.0

FATIGUE_COOLDOWN     = 300  # 5 minutes
EYES_CLOSED_COOLDOWN = 180  # 3 minutes
YAWN_COOLDOWN        = 120  # 2 minutes

monitoring_thread = None
is_monitoring     = False
tray_icon         = None
icon_idle, icon_active, icon_alert = None, None, None

# ==============================================================================
# ALERT DISPATCH SYSTEM
# ==============================================================================

def speak_alert(alert_type):
    # Must initialize pyttsx3 inside this function, inside the daemon thread.
    # Reason: pyttsx3's internal event loop (runAndWait) must be called from
    # the same thread that created the engine. Cross-thread use causes silent
    # failures or crashes on Linux with eSpeak-ng backend.
    engine = pyttsx3.init()
    engine.setProperty('rate', 140)
    engine.setProperty('volume', 0.85)
    
    # Direct string assignment - not voices[index].id.
    # gmw/en-gb-x-rp is the requested standard voice.
    # Confirmed working on this system. Do not change to index-based lookup.
    engine.setProperty('voice', 'gmw/en-gb-x-rp')

    if alert_type == "fatigue":
        text = (
            "Hey. NeuralFocus here. "
            "You have been showing signs of fatigue for a while. "
            "Please take a five minute break, "
            "look away from your screen, "
            "and rest your eyes. "
            "You will feel better for it."
        )
    elif alert_type == "eyes_closed":
        text = (
            "Hey. Are you feeling sleepy? "
            "Your eyes have been closed for a while. "
            "Maybe it is time for a short break. "
            "Even five minutes away from the screen can help."
        )
    else:
        engine.stop()
        return

    engine.say(text)
    engine.runAndWait()
    engine.stop()

# ==============================================================================
# TRAY ICON GENERATION
# ==============================================================================

def generate_tray_icons():
    """Generates the three tray icons programmatically using Pillow."""
    def create_circle_icon(circle_color):
        img = Image.new('RGB', (64, 64), color=(30, 30, 30))
        d = ImageDraw.Draw(img)
        # 10px margin on all sides gives bounding box (10, 10, 54, 54)
        d.ellipse([10, 10, 54, 54], fill=circle_color)
        return img
        
    idle   = create_circle_icon((80, 80, 80))   # Dark gray
    active = create_circle_icon((0, 200, 0))    # Green
    alert  = create_circle_icon((220, 0, 0))    # Red
    return idle, active, alert

def update_tray_icon(state):
    # state: "idle", "active", or "alert"
    # Protected by tray_lock because pystray icon updates are not thread-safe.
    # The callback runs on the monitoring daemon thread, but pystray's icon
    # object lives on the main thread - concurrent access without a lock
    # causes intermittent crashes on Linux.
    with tray_lock:
        if not tray_icon: return
        if state == "idle":
            tray_icon.icon  = icon_idle
            tray_icon.title = "NeuralFocus - Idle"
        elif state == "active":
            tray_icon.icon  = icon_active
            tray_icon.title = "NeuralFocus - Monitoring"
        elif state == "alert":
            tray_icon.icon  = icon_alert
            tray_icon.title = "NeuralFocus - Alert"

# ==============================================================================
# MENU CALLBACKS
# ==============================================================================

def on_start(icon, item):
    global is_monitoring, monitoring_thread
    if is_monitoring:
        return
        
    is_monitoring = True
    stop_event.clear()
    calibration_complete_event.clear()
    
    global last_fatigue_alert_time, last_eyes_closed_alert_time, last_yawn_alert_time
    last_fatigue_alert_time     = 0.0
    last_eyes_closed_alert_time = 0.0
    last_yawn_alert_time        = 0.0

    anomaly_detection.register_ui_callback(on_frame_received)
    
    monitoring_thread = threading.Thread(
        target=anomaly_detection.run,
        args=(stop_event,),
        daemon=True
    )
    monitoring_thread.start()
    
    update_tray_icon("active")
    
    plyer.notification.notify(
        title="NeuralFocus - Starting",
        message="Calibrating for 60 seconds. Sit upright, eyes open, mouth closed.",
        app_name="NeuralFocus",
        timeout=8
    )
    print("Monitoring thread started.")

def on_stop(icon, item):
    global is_monitoring
    if not is_monitoring:
        return
        
    stop_event.set()
    is_monitoring = False
    
    update_tray_icon("idle")
    
    plyer.notification.notify(
        title="NeuralFocus - Stopped",
        message="Monitoring has been stopped.",
        app_name="NeuralFocus",
        timeout=5
    )
    print("Monitoring stopped.")

def on_quit(icon, item):
    if is_monitoring:
        on_stop(icon, item)
        
    if monitoring_thread:
        monitoring_thread.join(timeout=3.0)
        
    print("NeuralFocus exiting.")
    icon.stop()
    sys.exit(0)

# ==============================================================================
# MONITORING CALLBACK
# ==============================================================================

def on_frame_received(event_dict, frame):
    global last_fatigue_alert_time, last_eyes_closed_alert_time, last_yawn_alert_time
    
    # Privacy: discard frame immediately
    # The numpy array is never stored, displayed, or processed here.
    # It exists only because anomaly_detection passes it - we ignore it.
    del frame

    # Calibration detection
    if event_dict is None:
        return
    if not calibration_complete_event.is_set():
        calibration_complete_event.set()
        plyer.notification.notify(
            title="NeuralFocus - Active",
            message="Calibration complete. Monitoring is now active.",
            app_name="NeuralFocus",
            timeout=6
        )
        print("Calibration complete. Live monitoring active.")

    status         = event_dict.get("status", "CLEAR")
    closure_frames = event_dict.get("closure_frames", 0)
    now            = time.time()

    # --- FATIGUE SUSTAINED ---
    if status == "FATIGUE" or status == "FATIGUE_SUSTAINED":
        with alert_lock:
            cooldown_ok = (now - last_fatigue_alert_time) > FATIGUE_COOLDOWN
        if cooldown_ok:
            with alert_lock:
                last_fatigue_alert_time = now
            plyer.notification.notify(
                title="NeuralFocus - Take a Break",
                message="Sustained fatigue detected. Rest your eyes for at least 5 minutes.",
                app_name="NeuralFocus",
                timeout=10
            )
            threading.Thread(
                target=speak_alert,
                args=("fatigue",),
                daemon=True
            ).start()
            update_tray_icon("alert")
            print("Alert dispatched: fatigue (notification + audio)")

    # --- YAWN ---
    elif status == "YAWN":
        with alert_lock:
            cooldown_ok = (now - last_yawn_alert_time) > YAWN_COOLDOWN
        if cooldown_ok:
            with alert_lock:
                last_yawn_alert_time = now
            plyer.notification.notify(
                title="NeuralFocus - Feeling Tired?",
                message="A yawn was detected. Consider some water or a short stretch.",
                app_name="NeuralFocus",
                timeout=6
            )
            # NO audio for yawn - notification only
            print("Alert dispatched: yawn (notification only)")

    # --- EYES CLOSED >= 10 SECONDS ---
    # Check independently of status string - closure_frames is always present.
    # This fires even if status is "CLEAR" because the closure counter
    # can be high while the Tier 1 combined alert is not yet triggered.
    if closure_frames >= 150:
        with alert_lock:
            cooldown_ok = (now - last_eyes_closed_alert_time) > EYES_CLOSED_COOLDOWN
        if cooldown_ok:
            with alert_lock:
                last_eyes_closed_alert_time = now
            plyer.notification.notify(
                title="NeuralFocus - Still There?",
                message="Your eyes have been closed for over 10 seconds. Time for a proper break.",
                app_name="NeuralFocus",
                timeout=10
            )
            threading.Thread(
                target=speak_alert,
                args=("eyes_closed",),
                daemon=True
            ).start()
            update_tray_icon("alert")
            print("Alert dispatched: eyes_closed (notification + audio)")

    # --- CLEAR: revert icon if previously in alert state ---
    if status == "CLEAR" and is_monitoring:
        update_tray_icon("active")

# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    print("NeuralFocus starting...")
    icon_idle, icon_active, icon_alert = generate_tray_icons()
    
    menu = pystray.Menu(
        pystray.MenuItem("NeuralFocus v1.0", None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Start Monitoring", on_start),
        pystray.MenuItem("Stop Monitoring", on_stop),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", on_quit),
    )
    
    tray_icon = pystray.Icon(
        name="NeuralFocus",
        icon=icon_idle,
        title="NeuralFocus - Idle",
        menu=menu
    )
    
    print("Tray icon active. Right-click to start monitoring.")
    tray_icon.run()
    # tray_icon.run() blocks the main thread - correct on Linux.
    # All monitoring happens on daemon threads spawned from menu callbacks.

