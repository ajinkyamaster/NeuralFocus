# Technical Overview

## Core Philosophy
NeuralFocus is designed as a privacy-first, on-device fatigue monitoring agent. 

## 4-Phase Architecture

1. **Sensor Phase (Engine):** 
   - Utilizes MediaPipe Face Mesh for robust, lightweight landmark detection.
   - Extracts localized points of interest (eyes, nose, mouth) while discarding the rest of the high-dimensional frame.

2. **Logic Phase (Math Utils):**
   - Transforms spatial 3D coordinates into robust scalar metrics.
   - Computes EAR (Eye Aspect Ratio) and MAR (Mouth Aspect Ratio).
   - Computes Head Pitch using a forehead-to-chin vertical axis.

3. **Brain Phase (Anomaly Detection):**
   - Implements an unsupervised, personalized baseline calibration window (60s).
   - Calculates a rolling Mean Vector ($\mu$) and Inverse Covariance Matrix ($\Sigma^{-1}$).
   - Uses the Mahalanobis Distance ($D_M(x)$) to score incoming state vectors for multivariate anomalies.

4. **Shell Phase (Daemon / UI):**
   - Manages threaded execution and non-blocking I/O.
   - Interfaces with OS-level notification systems (`plyer`) and TTS (`pyttsx3`).
