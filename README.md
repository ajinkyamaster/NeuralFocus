# NeuralFocus

NeuralFocus is a fatigue and drowsiness detection system that uses computer vision to monitor your facial features in real-time. It calibrates a personalized baseline and alerts you when significant deviations indicative of fatigue or sleepiness are detected.

## Architectural Design: The 4-Phase Architecture

1. **Sensor (`src/engine.py`):** Handles webcam capture and MediaPipe facial landmark extraction.
2. **Logic (`src/math_utils.py`):** Computes geometric metrics like Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), and Head Pitch.
3. **Brain (`src/anomaly_detection.py`):** Learns a statistical baseline for your face over 60 seconds (Mean and Covariance Matrix). It calculates the Mahalanobis Distance of your real-time features against this baseline to detect multivariate anomalies (e.g., your head dropping while your eyes close).
4. **Shell (`src/daemon.py` / `src/ui_shell.py`):** Manages the user interface, system tray integrations, and dispatching text-to-speech and desktop notification alerts.

### Mahalanobis Anomaly Detection Logic

Unlike simple thresholding, the Mahalanobis distance accounts for the correlation between different facial features. During the 60-second calibration phase, the system builds an inverse covariance matrix. Real-time inference calculates the distance of the current state vector `[EAR, Pitch]` from the baseline mean, scaled by this matrix. This allows the system to distinguish between a normal action (like a long blink while sitting upright) and true fatigue (a partial blink combined with a forward head droop).

## Privacy and Data Handling

> [!CAUTION]
> **Strict Ephemerality:** All video frames captured by the webcam must be destroyed immediately after feature extraction. The application strictly relies on `del frame` and garbage collection (`gc.collect()`) to guarantee that no image data is ever stored, written to disk, or transmitted. The software only retains mathematical vectors.

## Prerequisites

- Python 3.11+
- A working webcam

## Local Setup

1. Create a virtual environment: `python -m venv .venv`
2. Activate it: `source .venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Run the daemon: `python -m src.daemon`
   - *Note: On Linux, if you run the visual shell instead, you may need to export `QT_QPA_PLATFORM=xcb` to fix Wayland compatibility issues.*

## Docker Build & Run

To run the application in a Docker container, use the following commands. Note that passing webcam and X11 access is required.

**Build:**
```bash
docker build -t neural_focus_app .
```

**Run:**
```bash
docker run -it --rm \
    --device=/dev/video0:/dev/video0 \
    -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    neural_focus_app
```
