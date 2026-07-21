"""Phase 3 anomaly model for NeuralFocus: unsupervised fatigue detection via personal baseline calibration."""
# This module learns a per-user statistical baseline during a 60-second calibration window, then flags
# real-time deviations from that baseline as fatigue events using Z-score and Mahalanobis distance.
# BUG FIXES APPLIED:
#   Bug 1 — Head pitch formula replaced with cross-product face-normal approach (was ~106° at rest, now ~0°).
#   Bug 2 — Two-tier alert system added (Tier 2 catches micro-sleeps via closure frame counter).
#   Bug 3 — EAR threshold capped at 0.25 to prevent false positives at normal open-eye values.
#   New   — MAR (Mouth Aspect Ratio) and yawn detection added.

# ──────────────────────────────────────────────────────────────────────────────
# IMPORTS — every import is authorized in the project constraint list.
# ──────────────────────────────────────────────────────────────────────────────

import time  # Provides wall-clock timing for the 60-second calibration window and alert cooldowns.
from collections import deque  # A bounded deque implements the fixed-size rolling window with O(1) append/evict.

import cv2  # OpenCV handles webcam capture, frame display, text overlay, and keyboard input — already installed.
import mediapipe as mp  # MediaPipe provides the pre-trained face mesh model for landmark inference — already installed.
import numpy as np  # NumPy provides vectorized mean, std, covariance, matrix inverse, cross product, and linalg — already installed.
from scipy.spatial.distance import mahalanobis  # scipy.spatial.distance.mahalanobis computes the Mahalanobis distance
# from a point to a distribution given the inverse covariance matrix. This is the ONLY scipy usage authorized.

from src.engine import (  # Phase 1 helpers are imported to reuse the exact same landmark extraction pipeline.
    LEFT_EYE_INDICES,   # The six left-eye landmark indices needed for left-eye EAR computation.
    NOSE_TIP_INDICES,   # The single nose-tip index needed for head-pitch estimation.
    RIGHT_EYE_INDICES,  # The six right-eye landmark indices needed for right-eye EAR computation.
    equalize_frame_luminance,   # Histogram equalization normalizes lighting before landmark inference.
    extract_selected_landmarks,  # Extracts only the 13 Phase-2-relevant landmarks from the full mesh.
)

from src.math_utils import (  # Phase 2 math functions are imported to avoid duplicating the EAR formula.
    eye_aspect_ratio,      # Computes the Soukupová & Čech Eye Aspect Ratio from six landmark points.
    euclidean_distance,    # 3D Euclidean distance between two MediaPipe landmark points — needed for MAR.
    # BUG 1 FIX: compute_head_pitch is NO LONGER imported. The atan2-based formula produced ~106° at rest
    # because atan2(positive_vertical_offset, negative_depth_offset) lands in quadrant 2 of the atan2 plane.
    # Replaced by compute_head_pitch_cross_product() defined below.
)

_ui_callback = None
DEBUG_MODE = False

def register_ui_callback(fn):
    global _ui_callback
    _ui_callback = fn

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS — every value has a statistical or engineering justification.
# ──────────────────────────────────────────────────────────────────────────────

# Frame-rate target: 12 FPS is the midpoint of the 10-15 FPS design envelope from Phases 1 and 2.
TARGET_FPS = 12.0  # Matching the upstream capture cadence ensures consistent temporal spacing in the time series.
FRAME_INTERVAL_SECONDS = 1.0 / TARGET_FPS  # Pre-computed reciprocal avoids repeated division in the hot loop.

# Calibration duration: 60 seconds is long enough to capture natural micro-variations in EAR and pitch
# (blinks, small head adjustments) while short enough that the user won't lose patience.
CALIBRATION_DURATION_SECONDS = 60.0  # This is the wall-clock length of the baseline-collection window.

# Minimum calibration samples: 30 data points is the statistical floor for a meaningful mean and
# standard deviation estimate. Below this, the sample covariance matrix is unreliable and the
# standard deviation may be dominated by sampling noise rather than true population spread.
MIN_CALIBRATION_SAMPLES = 30  # Fewer than 30 samples makes the baseline statistically unsound.

# Rolling window size: 150 frames at ~15 FPS covers ~10 seconds. This window is used to compute the
# sustained-EAR mean (Condition D of the Tier 1 alert logic). A 10-second window smooths out transient
# events like blinks (~200ms = 3 frames) while still being responsive enough to detect genuine
# drowsiness episodes that typically develop over 5-15 seconds.
ROLLING_WINDOW_SIZE = 150  # Approximately 10 seconds of history at the expected capture cadence.

# Z-score threshold: |z| > 2.5 corresponds to the ~99.4th percentile of a Gaussian distribution.
# This means a feature value must be ~2.5 standard deviations from the calibration mean to be flagged.
# Chosen to be strict enough to avoid blink false positives (blinks cause brief EAR dips of ~1-2σ)
# while still catching genuine fatigue-level deviations.
Z_SCORE_THRESHOLD = 2.5  # Per-feature anomaly threshold in standard-deviation units.

# Mahalanobis distance threshold: 3.0 is the multivariate analog of a ~3σ boundary. In a bivariate
# Gaussian, a Mahalanobis distance of 3.0 corresponds to roughly the 98.9th percentile contour.
# This captures combined EAR+pitch deviations that respect the correlation structure between features.
MAHALANOBIS_THRESHOLD = 3.0  # Combined-vector anomaly threshold accounting for feature correlation.

# BUG 3 FIX: Changed from 2.0 to 1.5 per the revised Tier 1 spec. The Tier 1 alert requires ALL FOUR
# conditions to be true simultaneously, so the multiplier can be less strict on individual conditions
# while the AND-gate prevents false positives.
ALERT_EAR_MULTIPLIER = 1.5  # EAR must drop this many σ below baseline mean to satisfy Condition A1.
ALERT_PITCH_MULTIPLIER = 2.0  # Pitch must rise this many σ above baseline mean to satisfy Condition B1.

# Sustained EAR multiplier: The rolling-window mean EAR must be below (mean - 1.5*std). The 1.5
# multiplier is intentionally set to match ALERT_EAR_MULTIPLIER because averaging over 150 frames
# already smooths out transient dips. A sustained 1.5σ deviation across 10 seconds is a strong
# fatigue indicator even though any single frame at 1.5σ might be noise.
SUSTAINED_EAR_MULTIPLIER = 1.5  # Window mean EAR must be this many σ below baseline for Condition D1.

# BUG 3 FIX: Cap the baseline-relative EAR threshold at 0.25 to prevent normal open-eye EAR values
# from satisfying the fatigue condition when baseline_std is unusually small. An EAR of 0.25+ is
# unambiguously an open eye across all face geometries studied in blink detection literature.
# Without this cap, a tight baseline (e.g., mean=0.36, std=0.02) produces a threshold of
# 0.36 - 1.5*0.02 = 0.33, which falsely flags normal open eyes.
EAR_THRESHOLD_CAP = 0.25  # Maximum allowed value for the baseline-relative EAR threshold.

# BUG 3 FIX: Absolute EAR floor below which eyes are unambiguously closed regardless of baseline.
# An EAR of 0.18 or below indicates near-complete eyelid closure in the Soukupová & Čech metric
# across typical webcam viewing distances.
EAR_ABSOLUTE_FLOOR = 0.18  # EAR below this is always considered closed, bypassing baseline-relative logic.

# BUG 2 FIX: Tier 2 (acute eye closure) constants.
# The closure EAR threshold of 0.20 is slightly above the absolute floor (0.18) because Tier 2
# counts consecutive frames of closure, so a slightly higher threshold captures the onset of closure
# before EAR drops to its minimum. Empirically, voluntary eye closure produces EAR in the 0.10-0.18
# range, while drowsy partial closure hovers around 0.18-0.22.
CLOSURE_EAR_THRESHOLD = 0.20  # EAR below this increments the closure frame counter.

# BUG 2 FIX: 10 consecutive frames at ~15 FPS ≈ 0.67 seconds. This is long enough to distinguish
# a micro-sleep from a normal blink (~3 frames = 0.2 seconds) but short enough to catch dangerous
# eye closures before they exceed 1 second.
CLOSURE_FRAME_THRESHOLD = 10  # Minimum consecutive low-EAR frames to trigger a Tier 2 alert.

# Tier 1 alert cooldown: 30 seconds between consecutive Tier 1 alerts prevents console flooding
# during a sustained fatigue episode.
TIER1_COOLDOWN_SECONDS = 30.0  # Minimum wall-clock gap between consecutive Tier 1 fatigue alerts.

# BUG 2 FIX: Tier 2 has a shorter 10-second cooldown because micro-sleeps are brief, dangerous events
# that the user should be warned about more aggressively than sustained drowsiness.
TIER2_COOLDOWN_SECONDS = 10.0  # Minimum wall-clock gap between consecutive Tier 2 eye-closure alerts.

# MAR (Mouth Aspect Ratio) yawn detection constants.
# Yawn threshold: a MAR > 0.5 indicates the mouth is wide open. During normal speech, MAR rarely
# exceeds 0.4. A sustained MAR > 0.5 for 15+ frames (~1 second) is characteristic of a yawn.
MAR_YAWN_THRESHOLD = 0.5  # MAR above this is considered a yawn-like mouth opening.

# Yawn frame threshold: 15 frames at ~15 FPS ≈ 1 second. Yawns typically last 4-7 seconds, so
# 1 second is a conservative early-detection trigger.
YAWN_FRAME_THRESHOLD = 15  # Minimum consecutive high-MAR frames to trigger a yawn alert.

# Yawn cooldown: 10 seconds between yawn alerts prevents spam during a single prolonged yawn.
YAWN_COOLDOWN_SECONDS = 10.0  # Minimum wall-clock gap between consecutive yawn alerts.

# ──────────────────────────────────────────────────────────────────────────────
# MOUTH LANDMARK INDICES — used for MAR computation.
# MediaPipe Face Mesh inner lip landmarks define the mouth opening geometry.
# ──────────────────────────────────────────────────────────────────────────────

# Upper lip landmarks (inner edge): left, center, right.
# These three points define the top boundary of the mouth opening.
UPPER_LIP_LEFT_INDEX = 81    # Inner upper lip, left of center.
UPPER_LIP_CENTER_INDEX = 13  # Inner upper lip, center (directly above lower lip center).
UPPER_LIP_RIGHT_INDEX = 311  # Inner upper lip, right of center.

# Lower lip landmarks (inner edge): left, center, right.
# These three points define the bottom boundary of the mouth opening.
LOWER_LIP_LEFT_INDEX = 178   # Inner lower lip, left of center.
LOWER_LIP_CENTER_INDEX = 14  # Inner lower lip, center (directly below upper lip center).
LOWER_LIP_RIGHT_INDEX = 402  # Inner lower lip, right of center.

# Mouth corner landmarks: used for the horizontal reference distance.
MOUTH_LEFT_CORNER_INDEX = 78   # Left corner of the mouth.
MOUTH_RIGHT_CORNER_INDEX = 308  # Right corner of the mouth.


# ──────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────

def compute_head_pitch_cross_product(primary_face_landmarks):
    """Compute head pitch from the face's vertical axis (forehead-to-chin line).

    BUG 1 FIX (REVISION 2): The original atan2 formula produced ~106° at rest.
    The cross-product face-normal + arccos approach (first fix attempt) also failed
    because the face plane in MediaPipe coordinates is nearly parallel to the XY image
    plane. This makes the face normal nearly parallel to [0,0,1], so:
        arccos(dot(normal, [0,0,1])) ≈ 13° (NOT 90° as assumed)
        13° - 90° = -77° at rest (observed: -43° to -54°)

    ROOT CAUSE OF THE arccos FAILURE:
    ─────────────────────────────────
    MediaPipe normalizes X,Y to [0,1] but Z is a relative depth offset on a much
    smaller scale (~±0.05). The face "plane" defined by three landmarks (two eyes +
    nose) exists almost entirely in the XY image plane, with tiny Z perturbations.
    The cross product of two nearly-XY vectors produces a normal that is nearly pure Z.
    Since [0,0,1] is also pure Z, the angle between them is near 0°, not 90°.

    THE CORRECTED APPROACH — Forehead-Chin Vertical Axis:
    ─────────────────────────────────────────────────────
    Instead of computing a face-plane normal, we directly measure the tilt of the
    face's own vertical axis using two stable landmarks:
        - Forehead (landmark 10): top of the forehead, above the brow ridge
        - Chin (landmark 152): bottom of the chin

    The vector from chin to forehead IS the face's vertical axis. When upright,
    this vector points nearly straight up (-Y in MediaPipe's Y-down coordinates)
    with minimal Z offset. The pitch angle is computed as:

        dy = forehead.y - chin.y    (negative when upright: forehead is above chin)
        dz = forehead.z - chin.z    (near zero when upright: both at similar depth)
        pitch = atan2(dz, -dy)

    Why this works:
        - Upright: dz ≈ 0, -dy > 0  → atan2(0, positive) ≈ 0°       ← CORRECT
        - Forward droop: forehead recedes (dz > 0), -dy shrinks
                         → atan2(positive, smaller) → positive angle  ← CORRECT
        - Backward tilt: forehead approaches (dz < 0)
                         → atan2(negative, ...) → negative angle      ← CORRECT

    Expected output ranges:
        - Resting upright: -5° to +5°
        - Forward droop (fatigue): +15° to +45°
        - Backward tilt: -15° to -45°
    """
    # Landmark 10: forehead — the top anchor of the face's vertical axis.
    # This point sits above the brow ridge and moves with head tilt.
    forehead = primary_face_landmarks.landmark[10]

    # Landmark 152: chin — the bottom anchor of the face's vertical axis.
    # This point sits at the bottom of the jawline and is the pivot reference for pitch.
    chin = primary_face_landmarks.landmark[152]

    # Compute the chin-to-forehead vector components in the YZ plane.
    # We only need Y and Z because pitch is rotation around the X-axis (horizontal axis),
    # which manifests as movement in the YZ plane.

    # dy: vertical displacement of forehead relative to chin.
    # In MediaPipe's Y-down coordinate system, Y=0 is the top of the frame and Y=1 is the bottom.
    # When sitting upright, the forehead is ABOVE the chin, so forehead.y < chin.y, making dy NEGATIVE.
    # The magnitude of dy shrinks as the head tilts (face approaches horizontal).
    dy = forehead.y - chin.y  # Negative when upright (forehead above chin in Y-down space).

    # dz: depth displacement of forehead relative to chin.
    # MediaPipe Z is a relative depth offset: negative = closer to camera, positive = further.
    # When upright, forehead and chin are at roughly similar depths, so dz ≈ 0.
    # When the head droops forward: the forehead recedes from the camera (Z increases) while
    # the chin stays put or approaches, making dz POSITIVE.
    # When the head tilts backward: the forehead approaches the camera (Z decreases), making dz NEGATIVE.
    dz = forehead.z - chin.z  # Near zero at rest; positive during forward droop.

    # Compute pitch using atan2 for a signed, quadrant-aware angle.
    # atan2(dz, -dy):
    #   - The first argument (dz) represents the "forward/backward" component of the tilt.
    #   - The second argument (-dy) is negated because dy is negative when upright,
    #     and we want the reference direction (straight up) to map to angle 0°.
    #   - atan2(0, positive) = 0° when upright (dz≈0, -dy>0).           ← Correct rest value
    #   - atan2(positive, decreasing) → increasing positive angle.       ← Forward droop
    #   - atan2(negative, decreasing) → increasing negative angle.       ← Backward tilt
    pitch_radians = np.arctan2(dz, -dy)

    # Convert radians to degrees for human readability and threshold comparison.
    pitch_degrees = float(np.degrees(pitch_radians))

    # SIGN RECOVERY using the face-plane normal's Y-component.
    p_left_eye = primary_face_landmarks.landmark[33]    # Left eye outer corner.
    p_right_eye = primary_face_landmarks.landmark[263]  # Right eye outer corner.
    p_nose_tip = primary_face_landmarks.landmark[1]     # Nose tip.
    point_a = np.array([p_left_eye.x, p_left_eye.y, p_left_eye.z], dtype=np.float64)
    point_b = np.array([p_right_eye.x, p_right_eye.y, p_right_eye.z], dtype=np.float64)
    point_c = np.array([p_nose_tip.x, p_nose_tip.y, p_nose_tip.z], dtype=np.float64)
    vec_horizontal = point_b - point_a  # Left-to-right across the eye line.
    vec_nose = point_c - point_a        # Left eye corner to nose tip.
    face_normal = np.cross(vec_horizontal, vec_nose)  # Face-plane normal vector.
    norm_mag = np.linalg.norm(face_normal)
    if norm_mag > 1e-8:  # Only disambiguate if the normal is well-defined.
        face_normal = face_normal / norm_mag  # Normalize to unit vector.
        
        # CORRECTED SIGN RECOVERY:
        # On this camera geometry, face_normal[1] > 0 means the face normal points
        # downward in screen space, which corresponds to the head drooping FORWARD
        # (chin toward chest) — this is the fatigue direction and must be POSITIVE pitch.
        # face_normal[1] < 0 means the face normal points upward in screen space,
        # corresponding to head tilting BACKWARD — this must be NEGATIVE pitch.
        # This is the OPPOSITE of the initial assumption because MediaPipe's face
        # normal direction depends on the cross product operand order and the
        # camera's physical mounting angle (laptop camera above eye level vs
        # external camera at eye level changes the normal orientation).
        if face_normal[1] > 0:
            pitch_degrees = abs(pitch_degrees)   # forward droop = positive
        else:
            pitch_degrees = -abs(pitch_degrees)  # backward tilt = negative

        # NOTE: After any sign convention change, full recalibration is required.
        # The baseline statistics must be recomputed from scratch with the
        # corrected pitch sign. Do not attempt to negate the stored baseline.

    return pitch_degrees


def compute_mar(primary_face_landmarks):
    """Compute the Mouth Aspect Ratio (MAR) from inner lip landmarks.

    MAR follows the same geometric principle as EAR (Soukupová & Čech, 2016):
    it is the ratio of vertical mouth opening to horizontal mouth width.

    Formula: MAR = (v1 + v2 + v3) / (2.0 * h)
      v1 = dist(upper_lip_left,  lower_lip_left)   — left vertical opening
      v2 = dist(upper_lip_center, lower_lip_center) — center vertical opening
      v3 = dist(upper_lip_right, lower_lip_right)   — right vertical opening
      h  = dist(mouth_left_corner, mouth_right_corner) — horizontal width

    Returns a float:
      - ~0.1-0.3 at rest (mouth closed or slightly open)
      - >0.5 during a yawn (mouth wide open)
    """
    # Extract the eight inner lip landmark objects needed for the MAR formula.
    ul_left = primary_face_landmarks.landmark[UPPER_LIP_LEFT_INDEX]     # Upper lip inner edge, left.
    ul_center = primary_face_landmarks.landmark[UPPER_LIP_CENTER_INDEX]  # Upper lip inner edge, center.
    ul_right = primary_face_landmarks.landmark[UPPER_LIP_RIGHT_INDEX]   # Upper lip inner edge, right.
    ll_left = primary_face_landmarks.landmark[LOWER_LIP_LEFT_INDEX]     # Lower lip inner edge, left.
    ll_center = primary_face_landmarks.landmark[LOWER_LIP_CENTER_INDEX]  # Lower lip inner edge, center.
    ll_right = primary_face_landmarks.landmark[LOWER_LIP_RIGHT_INDEX]   # Lower lip inner edge, right.
    corner_left = primary_face_landmarks.landmark[MOUTH_LEFT_CORNER_INDEX]   # Left mouth corner.
    corner_right = primary_face_landmarks.landmark[MOUTH_RIGHT_CORNER_INDEX]  # Right mouth corner.

    # Compute the three vertical distances (upper-to-lower lip at left, center, right).
    # These collapse toward zero when the mouth is closed and increase when the mouth opens (yawning).
    v1 = euclidean_distance(ul_left, ll_left)      # Left vertical opening.
    v2 = euclidean_distance(ul_center, ll_center)   # Center vertical opening (largest during yawn).
    v3 = euclidean_distance(ul_right, ll_right)     # Right vertical opening.

    # Compute the horizontal distance (left-to-right mouth corners).
    # This stays relatively stable regardless of mouth opening, serving as a normalizing reference.
    h = euclidean_distance(corner_left, corner_right)

    # Guard against zero horizontal distance (would cause division by zero).
    if h < 1e-8:
        return 0.0  # Degenerate case — return closed-mouth MAR.

    # MAR formula: average of three vertical distances normalized by horizontal width.
    # The factor of 2.0 in the denominator matches the EAR convention for scale consistency.
    mar = (v1 + v2 + v3) / (2.0 * h)

    return float(mar)


def extract_frame_features(face_mesh_results, primary_face_landmarks):
    """Extract avg_EAR, head_pitch_degrees, and MAR from a single frame's detected landmarks.

    This function encapsulates the Phase 2 math pipeline (EAR + head pitch) plus MAR computation
    so the main loop stays clean. It returns a tuple (avg_EAR, head_pitch_degrees, mar) or raises
    ValueError if landmarks cannot be processed.

    BUG 1 FIX: Uses compute_head_pitch_cross_product() instead of the old atan2-based
    compute_head_pitch() from math_engine.py.
    """
    # Build the six-point landmark-object lists needed by the EAR formula.
    left_eye_landmark_objects = [  # Left eye uses indices defined in Phase 1's vision_engine.py.
        primary_face_landmarks.landmark[index] for index in LEFT_EYE_INDICES
    ]
    right_eye_landmark_objects = [  # Right eye uses the mirrored index set from Phase 1.
        primary_face_landmarks.landmark[index] for index in RIGHT_EYE_INDICES
    ]

    # Compute per-eye EAR using the Soukupová & Čech formula from Phase 2.
    ear_left = eye_aspect_ratio(left_eye_landmark_objects)  # Left-eye aspect ratio (higher = more open).
    ear_right = eye_aspect_ratio(right_eye_landmark_objects)  # Right-eye aspect ratio.
    avg_ear = (ear_left + ear_right) / 2.0  # Averaging both eyes is more robust against partial occlusion.

    # BUG 1 FIX: Compute head pitch using the cross-product face-normal approach.
    # The old atan2 formula produced ~106-132° at rest because it measured the angle from the
    # depth axis to the nose-eye vector in MediaPipe's Y-down coordinate system, landing in
    # quadrant 2 of the atan2 plane. The new formula computes the face-plane normal and measures
    # its inclination relative to the world Z-axis, producing ~0° at rest.
    head_pitch_degrees = compute_head_pitch_cross_product(primary_face_landmarks)

    # Compute MAR (Mouth Aspect Ratio) for yawn detection.
    mar = compute_mar(primary_face_landmarks)

    return avg_ear, head_pitch_degrees, mar  # Three scalars: EAR, pitch, and mouth opening.


def compute_z_scores(current_vector, baseline_mean, baseline_std):
    """Compute per-feature Z-scores for the current observation against the calibration baseline.

    Z-score formula: z_j = (x_j - μ_j) / σ_j  for each feature j.
    This measures how many standard deviations the current value is from the baseline mean.
    A positive z_EAR means EAR is above baseline (more open eyes than normal).
    A negative z_EAR means EAR is below baseline (more closed eyes than normal — potential drowsiness).
    A positive z_pitch means pitch is above baseline (head drooping forward).
    """
    # Element-wise subtraction and division produces a z-score for each of the two features.
    z_scores = (current_vector - baseline_mean) / baseline_std  # Shape [2]: [z_EAR, z_pitch].
    return z_scores[0], z_scores[1]  # Unpack into named scalars for clarity in alert logic.


def compute_mahalanobis_distance(current_vector, baseline_mean, baseline_cov_inv):
    """Compute the Mahalanobis distance of the current observation from the baseline distribution.

    Mahalanobis distance formula: D = sqrt( (x - μ)^T · Σ^{-1} · (x - μ) )
    Unlike Z-score, this accounts for correlation between EAR and pitch.
    If EAR and pitch tend to move together during normal wakefulness, the Mahalanobis distance
    will penalize patterns where they deviate in unusual *combinations*, not just individually.

    scipy.spatial.distance.mahalanobis(u, v, VI) computes sqrt( (u-v)^T · VI · (u-v) )
    where VI is the INVERSE covariance matrix, which we precomputed during calibration.
    """
    # The scipy function expects 1-D arrays and the inverse covariance matrix.
    return mahalanobis(current_vector, baseline_mean, baseline_cov_inv)


def check_fatigue_conditions_tier1(
    current_ear,
    current_pitch,
    mahal_dist,
    window_mean_ear,
    baseline_mean,
    baseline_std,
    cov_is_singular,
):
    """Evaluate the four-condition Tier 1 (sustained fatigue) alert logic.

    ALL four conditions must be True simultaneously for a Tier 1 fatigue alert to fire.
    Requiring all four eliminates:
      - Blink artifacts (brief EAR dips don't sustain across the 150-frame window mean).
      - Single-frame noise (Mahalanobis catches only genuinely anomalous combined vectors).
      - Postural false positives (head pitch alone is not sufficient without EAR confirmation).

    BUG 3 FIX: Condition A1 uses a GUARDED threshold — the baseline-relative threshold is capped
    at 0.25 so that normal open-eye EAR values (0.25+) can never satisfy the fatigue condition,
    regardless of how tight the baseline std is. An additional absolute floor of 0.18 provides
    a bypass for unambiguously closed eyes.

    BUG 2 FIX (Tier 1 refinement): Condition B1 now requires head_pitch_degrees > 0 as a guard
    to ensure backward head tilts (negative pitch) never contribute to a fatigue alert.

    Returns True if all conditions are met, False otherwise.
    """
    # Condition A1: Current EAR is below the GUARDED threshold OR below the absolute floor.
    # BUG 3 FIX: Cap the baseline-relative threshold at 0.25 to prevent normal open-eye EAR
    # values from satisfying the fatigue condition when baseline_std is unusually small.
    # Example without cap: mean=0.36, std=0.02 → threshold = 0.36 - 1.5*0.02 = 0.33
    #   EAR=0.33 (normal open eye) would falsely trigger Condition A.
    # Example with cap: min(0.33, 0.25) = 0.25 → EAR=0.33 does NOT trigger. Correct.
    baseline_relative_threshold = baseline_mean[0] - ALERT_EAR_MULTIPLIER * baseline_std[0]
    effective_ear_threshold = min(baseline_relative_threshold, EAR_THRESHOLD_CAP)
    # The OR with EAR_ABSOLUTE_FLOOR ensures unambiguously closed eyes (EAR < 0.18) always
    # satisfy this condition, even if the baseline-relative threshold is very low.
    condition_a = (current_ear < effective_ear_threshold) or (current_ear < EAR_ABSOLUTE_FLOOR)

    # Condition B1: Current head pitch exceeds (baseline_mean_pitch + 2.0 * baseline_std_pitch)
    # AND head_pitch_degrees > 5.0.
    # Hard floor of +5.0° on pitch: values between 0° and +5° are normal head
    # micro-movements and should not satisfy the fatigue pitch condition.
    # This prevents alert-triggering during ordinary postural sway.
    # The guard also ensures backward head tilts (negative pitch) never contribute
    # to fatigue detection. Only meaningful forward drooping (> 5°) is fatigue-relevant.
    pitch_threshold = baseline_mean[1] + ALERT_PITCH_MULTIPLIER * baseline_std[1]
    condition_b = (current_pitch > pitch_threshold) and (current_pitch > 5.0)

    # Condition C1: Mahalanobis distance exceeds 3.0.
    # The combined EAR+pitch vector is statistically anomalous when accounting for correlation.
    # If covariance was singular, this condition is automatically True (fallback to Z-score-only detection).
    if cov_is_singular:
        condition_c = True  # Fallback: skip Mahalanobis, rely on Z-score conditions only.
    else:
        condition_c = mahal_dist > MAHALANOBIS_THRESHOLD

    # Condition D1: Rolling window mean EAR is below a GUARDED threshold.
    # Apply the same 0.25 cap to Condition D that we apply to Condition A.
    # Without this cap, a tight calibration baseline_std can set the threshold
    # at 0.33+, which is a normal open-eye value and would satisfy this
    # condition trivially, making the window mean check meaningless.
    # This ensures the low EAR is sustained over ~10 seconds, not just a single blink.
    # A blink lasts ~200ms (3 frames at 15 FPS), which barely moves the 150-frame window mean.
    sustained_ear_threshold = min(
        baseline_mean[0] - SUSTAINED_EAR_MULTIPLIER * baseline_std[0],
        EAR_THRESHOLD_CAP  # Cap at 0.25 — same guard as Condition A.
    )
    condition_d = window_mean_ear < sustained_ear_threshold

    # All four must be True simultaneously — this AND-gate eliminates false positives.
    return condition_a and condition_b and condition_c and condition_d


# ──────────────────────────────────────────────────────────────────────────────
# MAIN RUNTIME — Calibration Stage, then Live Monitoring Stage
# ──────────────────────────────────────────────────────────────────────────────

def run(stop_event=None):
    """Run the two-stage anomaly detection pipeline: calibrate, then monitor.
    """

    # ── MediaPipe and OpenCV initialization ──────────────────────────────────
    mp_face_mesh = mp.solutions.face_mesh  # Alias for concise access to the Face Mesh solution.
    mp_drawing = mp.solutions.drawing_utils  # Drawing utilities for face mesh overlay on the video frame.
    mp_drawing_styles = mp.solutions.drawing_styles  # Default mesh drawing styles for visual consistency.

    # Open the default webcam (index 0) for on-device, privacy-preserving capture.
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():  # Fail immediately if no camera is available to avoid null-frame loops.
        print("ERROR: Unable to open webcam.")
        return  # Early exit prevents running the pipeline with an invalid capture handle.

    # Initialize the Face Mesh model with the same parameters as Phases 1 and 2.
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,          # Single-user fatigue monitor — only one face is needed.
        refine_landmarks=True,    # Landmark refinement improves eye-region precision for EAR stability.
        min_detection_confidence=0.5,  # Balanced threshold: responsive but not overly noisy.
        min_tracking_confidence=0.5,   # Balanced tracking for stable frame-to-frame landmark continuity.
    ) as face_mesh:

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 1: CALIBRATION (unchanged from previous version)
        # ══════════════════════════════════════════════════════════════════════

        # Print the calibration banner so the user knows to sit still and look at the camera.
        print("============================================")
        print("NeuralFocus — Calibration Mode")
        print("Sit upright, eyes open, rested posture.")
        print("Collecting baseline for 60 seconds...")
        print("============================================")

        # This list will accumulate [avg_EAR, head_pitch_degrees] vectors from every valid frame
        # during the calibration window. It grows dynamically because the number of valid frames
        # depends on face visibility and camera stability.
        calibration_samples = []  # Each element is a 2-element list: [avg_EAR, head_pitch_degrees].

        # Record the wall-clock start time of calibration.
        calibration_start_time = time.time()  # time.time() gives Unix epoch seconds for wall-clock measurement.

        # ── Calibration frame loop ───────────────────────────────────────────
        while True:
            loop_start_time = time.perf_counter()  # High-resolution timer for per-frame FPS throttling.

            # Check if the 60-second calibration window has elapsed.
            elapsed_calibration = time.time() - calibration_start_time  # Wall-clock seconds since calibration began.
            if elapsed_calibration >= CALIBRATION_DURATION_SECONDS:
                break  # Exit calibration loop — proceed to baseline computation.

            # Compute remaining seconds for the countdown overlay on the video frame.
            remaining_seconds = int(CALIBRATION_DURATION_SECONDS - elapsed_calibration)

            # Capture a frame from the webcam into RAM (no disk writes — privacy preserved).
            frame_available, frame = cap.read()
            if not frame_available:  # Transient camera read failure — skip this iteration.
                continue  # Do not count failed reads toward calibration time.

            if stop_event is not None and stop_event.is_set():
                break

            # Apply the same luminance normalization as Phases 1 and 2 for consistent input conditioning.
            normalized_frame = equalize_frame_luminance(frame)
            # Convert BGR to RGB because MediaPipe's Face Mesh expects RGB input.
            rgb_frame = cv2.cvtColor(normalized_frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False  # Non-writeable hint can reduce memory copies during inference.
            results = face_mesh.process(rgb_frame)  # Run the face mesh model to produce landmark predictions.
            rgb_frame.flags.writeable = True  # Restore writeability for safe downstream handling.

            try:
                # If no face was detected, raise to skip this frame silently.
                if not results.multi_face_landmarks:
                    raise ValueError("No face detected")  # Routes to the except block for clean skip.

                # Use the first (and only, since max_num_faces=1) detected face.
                primary_face_landmarks = results.multi_face_landmarks[0]

                # Run Phase 1 extraction to verify landmarks are available.
                _ = extract_selected_landmarks(primary_face_landmarks)

                # Compute the three scalar features using the updated pipeline.
                # Note: MAR is computed but not stored during calibration — baseline is EAR + pitch only.
                avg_ear, head_pitch_degrees, _ = extract_frame_features(results, primary_face_landmarks)

                # Append the feature vector to the calibration sample list.
                calibration_samples.append([avg_ear, head_pitch_degrees])

                # Draw the face mesh overlay for visual feedback during calibration.
                mp_drawing.draw_landmarks(
                    image=normalized_frame,
                    landmark_list=primary_face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,  # Omit point dots for a cleaner overlay.
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style(),
                )

            except Exception:
                # Invalid frame: face not visible, landmarks incomplete, or math error.
                # Silently skip — do not add to calibration_samples.
                pass

            # Overlay the calibration countdown text on the video frame in green.
            cv2.putText(
                normalized_frame,
                f"CALIBRATING... {remaining_seconds}s remaining",  # Countdown gives the user feedback.
                (30, 50),          # Position: 30px from left, 50px from top.
                cv2.FONT_HERSHEY_SIMPLEX,  # Standard OpenCV font for readability.
                1.0,               # Font scale — large enough to be clearly visible.
                (0, 255, 0),       # Green color (BGR) — signals safe/normal state.
                2,                 # Line thickness for visibility against varied backgrounds.
                cv2.LINE_AA,       # Anti-aliased rendering for smooth text edges.
            )

            if _ui_callback is not None:
                _ui_callback(None, normalized_frame)

            if _ui_callback is None and DEBUG_MODE:
                # Display the annotated frame in the OpenCV window.
                cv2.imshow("NeuralFocus Phase 3 - Anomaly Model", normalized_frame)

            # FPS throttling: sleep if processing finished faster than the target frame interval.
            elapsed_loop = time.perf_counter() - loop_start_time
            remaining_loop = FRAME_INTERVAL_SECONDS - elapsed_loop
            if remaining_loop > 0:
                time.sleep(remaining_loop)  # Enforces the 12 FPS upper bound.

            # Explicit frame deletion satisfies the privacy mandate of not retaining image data.
            del frame

            # Poll for 'q' keypress to allow the user to abort calibration cleanly.
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Calibration aborted by user.")
                cap.release()
                cv2.destroyAllWindows()
                return  # Clean exit — no baseline was computed.

        # ── Calibration validation ───────────────────────────────────────────

        # Check that enough valid samples were collected for a statistically meaningful baseline.
        if len(calibration_samples) < MIN_CALIBRATION_SAMPLES:
            print(
                f"ERROR: Insufficient calibration data ({len(calibration_samples)} samples collected, "
                f"minimum is {MIN_CALIBRATION_SAMPLES})."
            )
            print("Ensure face is visible and rerun the script.")
            cap.release()
            cv2.destroyAllWindows()
            return  # Exit — baseline would be statistically unreliable.

        # ── Baseline computation ─────────────────────────────────────────────

        # Convert the list of samples to a numpy array for vectorized statistics.
        # Shape: [N, 2] where N is the number of valid calibration frames.
        samples_array = np.array(calibration_samples, dtype=np.float64)

        # Baseline mean: the column-wise arithmetic mean of all calibration samples.
        # Formula: μ_j = (1/N) * Σ x_{ij}  for j ∈ {EAR, pitch}
        # This is the center of the "normal" distribution for this specific user.
        baseline_mean = np.mean(samples_array, axis=0)  # Shape [2]: [mean_EAR, mean_pitch].

        # Baseline standard deviation: column-wise population std of all calibration samples.
        # Formula: σ_j = sqrt( (1/N) * Σ (x_{ij} - μ_j)^2 )
        # Using ddof=0 (population std) because the calibration window IS the full population
        # of rested behavior, not a sample drawn from a larger population.
        baseline_std = np.std(samples_array, axis=0)  # Shape [2]: [std_EAR, std_pitch].

        # Guard against zero standard deviation (would cause division-by-zero in Z-score).
        # This can happen if the user was perfectly still and every frame produced identical values.
        # Replace zeros with a tiny epsilon to keep Z-score computation numerically safe.
        baseline_std = np.where(baseline_std == 0, 1e-8, baseline_std)

        # Baseline covariance matrix: captures the joint variability and correlation between
        # EAR and pitch during the calibration window.
        # Formula: Σ = (1/(N-1)) * Σ (x_i - μ)(x_i - μ)^T  (unbiased estimator via ddof=1)
        # np.cov expects features as rows, so we transpose: samples_array.T has shape [2, N].
        baseline_cov = np.cov(samples_array.T)  # Shape [2, 2].

        # Attempt to invert the covariance matrix for Mahalanobis distance computation.
        # If the matrix is singular (determinant ≈ 0, e.g., when all samples lie on a line),
        # the inverse doesn't exist, and we fall back to Z-score-only anomaly detection.
        cov_is_singular = False  # Flag tracks whether Mahalanobis is available.
        baseline_cov_inv = None  # Will hold the 2×2 inverse covariance matrix if invertible.

        try:
            baseline_cov_inv = np.linalg.inv(baseline_cov)  # Matrix inverse for Mahalanobis.
        except np.linalg.LinAlgError:
            # The covariance matrix is singular — EAR and pitch are perfectly linearly dependent
            # in the calibration data, or there is zero variance on one axis.
            cov_is_singular = True
            print("WARNING: Covariance matrix singular — using Z-score fallback.")

        # Also check for near-singularity via determinant, which np.linalg.inv may not catch.
        if not cov_is_singular and np.abs(np.linalg.det(baseline_cov)) < 1e-12:
            cov_is_singular = True
            baseline_cov_inv = None  # Discard the numerically unstable inverse.
            print("WARNING: Covariance matrix singular — using Z-score fallback.")

        # Print the calibration completion summary with baseline statistics.
        print("============================================")
        print("Calibration Complete.")
        print(f"Samples Collected    : {len(calibration_samples)}")
        print(f"Baseline EAR         : {baseline_mean[0]:.4f} ± {baseline_std[0]:.4f}")
        print(f"Baseline Head Pitch  : {baseline_mean[1]:.4f} ± {baseline_std[1]:.4f}")
        print("Switching to Live Monitoring...")
        print("============================================")

        # ══════════════════════════════════════════════════════════════════════
        # STAGE 2: LIVE MONITORING
        # ══════════════════════════════════════════════════════════════════════

        # Initialize the rolling window as a bounded deque. When full, appending a new element
        # automatically evicts the oldest element (FIFO). This keeps memory usage O(1).
        # Each element is a 2-element list: [avg_EAR, head_pitch_degrees].
        rolling_window = deque(maxlen=ROLLING_WINDOW_SIZE)

        # Track the timestamp of the last Tier 1 alert to enforce the 30-second cooldown.
        last_tier1_alert_time = 0.0  # Initialized to 0 so the first alert can fire immediately.

        # BUG 2 FIX: Tier 2 (acute eye closure) state variables.
        # closure_frame_counter tracks consecutive frames where avg_EAR < CLOSURE_EAR_THRESHOLD.
        # It resets to 0 whenever EAR rises back above the threshold.
        closure_frame_counter = 0  # Consecutive low-EAR frames (reset on recovery).
        last_tier2_alert_time = 0.0  # Separate cooldown for Tier 2 alerts (10 seconds).

        # Yawn detection state variables.
        # yawn_frame_counter tracks consecutive frames where MAR > MAR_YAWN_THRESHOLD.
        yawn_frame_counter = 0  # Consecutive high-MAR frames (reset on recovery).
        last_yawn_alert_time = 0.0  # Separate cooldown for yawn alerts (10 seconds).

        # ── Live monitoring frame loop ───────────────────────────────────────
        while True:
            loop_start_time = time.perf_counter()  # High-resolution timer for FPS throttling.

            # Capture a frame from the webcam.
            frame_available, frame = cap.read()
            if not frame_available:  # Transient camera failure — skip silently.
                continue

            if stop_event is not None and stop_event.is_set():
                break

            # Apply the same preprocessing pipeline as calibration and Phases 1/2.
            normalized_frame = equalize_frame_luminance(frame)
            rgb_frame = cv2.cvtColor(normalized_frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = face_mesh.process(rgb_frame)
            rgb_frame.flags.writeable = True

            event_dict = None  # Ensure it is defined even if Exception is raised

            try:
                if not results.multi_face_landmarks:
                    raise ValueError("No face detected")  # Skip to except block.

                primary_face_landmarks = results.multi_face_landmarks[0]

                # Verify landmark extraction succeeds before computing features.
                _ = extract_selected_landmarks(primary_face_landmarks)

                # Compute the three scalar features for this frame.
                avg_ear, head_pitch_degrees, mar = extract_frame_features(results, primary_face_landmarks)

                # ── Update the rolling window ────────────────────────────────
                # Append the current feature vector. If the deque is full (150 elements),
                # the oldest entry is automatically evicted.
                rolling_window.append([avg_ear, head_pitch_degrees])

                # ── Compute the current feature vector as a numpy array ──────
                current_vector = np.array([avg_ear, head_pitch_degrees], dtype=np.float64)

                # ── SCORE A: Per-feature Z-scores ────────────────────────────
                # z_j = (x_j - μ_j) / σ_j
                # Measures how many standard deviations each feature is from the baseline mean.
                z_ear, z_pitch = compute_z_scores(current_vector, baseline_mean, baseline_std)

                # ── SCORE B: Mahalanobis distance ────────────────────────────
                # D = sqrt( (x - μ)^T · Σ^{-1} · (x - μ) )
                # Accounts for correlation between EAR and pitch.
                if cov_is_singular:
                    # Mahalanobis is unavailable — set distance to 0.0 and rely on Z-score conditions.
                    mahal_dist = 0.0
                else:
                    mahal_dist = compute_mahalanobis_distance(
                        current_vector, baseline_mean, baseline_cov_inv
                    )

                # ── Rolling window mean EAR ──────────────────────────────────
                # Compute the mean EAR across the rolling window for Condition D1.
                # This smooths out transient blink dips.
                window_array = np.array(rolling_window, dtype=np.float64)  # Convert deque to array.
                window_mean_ear = float(np.mean(window_array[:, 0]))  # Mean of the EAR column.

                # ── TIER 1: Sustained fatigue alert logic ─────────────────────
                is_tier1_fatigue = check_fatigue_conditions_tier1(
                    current_ear=avg_ear,
                    current_pitch=head_pitch_degrees,
                    mahal_dist=mahal_dist,
                    window_mean_ear=window_mean_ear,
                    baseline_mean=baseline_mean,
                    baseline_std=baseline_std,
                    cov_is_singular=cov_is_singular,
                )

                # ── BUG 2 FIX: TIER 2 — Acute eye closure detection ──────────
                # Increment the closure frame counter when EAR is below the closure threshold.
                # Reset to 0 when EAR recovers above the threshold.
                # This catches micro-sleeps (0.5-2 seconds of eye closure) independently of
                # pitch or Mahalanobis, which the Tier 1 rolling-window approach misses because
                # one frame of EAR=0.18 barely moves the 150-frame window mean.
                if avg_ear < CLOSURE_EAR_THRESHOLD:
                    closure_frame_counter += 1  # Eyes are closed this frame — extend the streak.
                else:
                    closure_frame_counter = 0  # Eyes are open — reset the streak.

                # Tier 2 fires when the closure streak reaches 10+ frames (~0.67 seconds).
                is_tier2_eyes_closed = closure_frame_counter >= CLOSURE_FRAME_THRESHOLD

                # ── Yawn detection ────────────────────────────────────────────
                # Increment the yawn frame counter when MAR exceeds the yawn threshold.
                # Reset to 0 when the mouth closes. MAR > 0.5 for 15+ frames (~1 second)
                # is characteristic of a yawn, not normal speech (which rarely exceeds MAR 0.4).
                if mar > MAR_YAWN_THRESHOLD:
                    yawn_frame_counter += 1  # Mouth is wide open this frame.
                else:
                    yawn_frame_counter = 0  # Mouth is closed/normal — reset.

                # Yawn alert fires at 15+ consecutive high-MAR frames.
                is_yawn = yawn_frame_counter >= YAWN_FRAME_THRESHOLD

                # ── Determine alert status and print alert blocks ─────────────
                current_time = time.time()  # Unix timestamp for cooldowns and the data contract.

                # Alert priority (highest wins for overlay):
                #   1. !! FATIGUE - SUSTAINED !!  (Tier 1)
                #   2. !! EYES CLOSED !!          (Tier 2)
                #   3. YAWN                       (Yawn detection)
                #   4. CLEAR                      (No alerts)
                alert_status = "CLEAR"  # Default — overridden if any alert condition is active.

                # --- Tier 1: Sustained fatigue alert ---
                if is_tier1_fatigue and (current_time - last_tier1_alert_time) >= TIER1_COOLDOWN_SECONDS:
                    alert_status = "!! FATIGUE - SUSTAINED !!"
                    last_tier1_alert_time = current_time  # Reset the Tier 1 cooldown timer.

                    # Print the high-visibility Tier 1 fatigue alert block.
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                    print("!! FATIGUE ALERT DETECTED                !!")
                    print(f"!! EAR        : {avg_ear:.4f}        !!")
                    print(f"!! Head Pitch : {head_pitch_degrees:.2f} deg  !!")
                    print(f"!! Mahal Dist : {mahal_dist:.4f}              !!")
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                elif is_tier1_fatigue:
                    # Conditions are met but cooldown is still active — status reflects state.
                    alert_status = "!! FATIGUE - SUSTAINED !!"

                # --- Tier 2: Acute eye closure alert ---
                # BUG 2 FIX: This fires independently of Tier 1, with its own 10-second cooldown.
                # It catches micro-sleeps that the rolling-window Condition D1 would miss.
                if is_tier2_eyes_closed and (current_time - last_tier2_alert_time) >= TIER2_COOLDOWN_SECONDS:
                    # Only override alert_status if Tier 1 is not active (Tier 1 has higher priority).
                    if not is_tier1_fatigue:
                        alert_status = "!! EYES CLOSED !!"
                    last_tier2_alert_time = current_time  # Reset the Tier 2 cooldown timer.

                    # Print the Tier 2 eye closure alert block.
                    closure_duration_seconds = closure_frame_counter / 15.0  # Approximate seconds at ~15 FPS.
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                    print("!! ALERT — EYES CLOSED                   !!")
                    print(f"!! EAR        : {avg_ear:.4f}        !!")
                    print(f"!! Duration   : {closure_frame_counter} frames ({closure_duration_seconds:.1f}s) !!")
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                elif is_tier2_eyes_closed and not is_tier1_fatigue:
                    # Tier 2 active but cooldown suppresses the printed block.
                    alert_status = "!! EYES CLOSED !!"

                # --- Yawn alert ---
                if is_yawn and (current_time - last_yawn_alert_time) >= YAWN_COOLDOWN_SECONDS:
                    # Only override alert_status if no higher-priority alert is active.
                    if not is_tier1_fatigue and not is_tier2_eyes_closed:
                        alert_status = "YAWN"
                    last_yawn_alert_time = current_time  # Reset the yawn cooldown timer.

                    # Print the yawn detection alert.
                    yawn_duration_seconds = yawn_frame_counter / 15.0
                    print(f">> YAWN DETECTED — {yawn_frame_counter} frames ({yawn_duration_seconds:.1f}s)")
                elif is_yawn and not is_tier1_fatigue and not is_tier2_eyes_closed:
                    alert_status = "YAWN"

                # ── Determine the status string for the Phase 4 data contract ─
                # The contract status reflects the highest-priority active condition,
                # regardless of cooldown. Phase 4's UI needs the true state every frame.
                if is_tier1_fatigue:
                    contract_status = "FATIGUE_SUSTAINED"
                elif is_tier2_eyes_closed:
                    contract_status = "EYES_CLOSED"
                elif is_yawn:
                    contract_status = "YAWN"
                else:
                    contract_status = "CLEAR"

                # ── Per-frame live monitoring console block ───────────────────
                if DEBUG_MODE:
                    print("----------------------------------------")
                    print("Live Monitor:")
                    print(f"  EAR             : {avg_ear:.4f}  (z={z_ear:+.2f})")
                    print(f"  Head Pitch      : {head_pitch_degrees:.2f}°   (z={z_pitch:+.2f})")
                    print(f"  MAR             : {mar:.4f}")
                    print(f"  Mahal Dist      : {mahal_dist:.4f}")
                    print(f"  Window EAR      : {window_mean_ear:.4f}")
                    print(f"  Closure Frames  : {closure_frame_counter}")
                    print(f"  Yawn Counter    : {yawn_frame_counter} frames")
                    print(f"  Alert Status    : {alert_status}")
                    print("----------------------------------------")

                # ── Draw face mesh overlay ────────────────────────────────────
                mp_drawing.draw_landmarks(
                    image=normalized_frame,
                    landmark_list=primary_face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style(),
                )

                # ── Overlay alert status text on the video frame ─────────────
                # Priority-based overlay: highest-priority alert wins.
                # 1. !! FATIGUE - SUSTAINED !!  -> red text
                # 2. !! EYES CLOSED !!          → orange text
                # 3. YAWN                       → yellow text
                # 4. CLEAR                      → green text
                if is_tier1_fatigue:
                    overlay_color = (0, 0, 255)        # BGR red — highest severity.
                    overlay_text = "!! FATIGUE - SUSTAINED !!"
                elif is_tier2_eyes_closed:
                    overlay_color = (0, 165, 255)      # BGR orange — acute closure warning.
                    overlay_text = "!! EYES CLOSED !!"
                elif is_yawn:
                    overlay_color = (0, 255, 255)      # BGR yellow — yawn indicator.
                    overlay_text = "YAWN"
                else:
                    overlay_color = (0, 255, 0)        # BGR green — all clear.
                    overlay_text = "CLEAR"

                cv2.putText(
                    normalized_frame,
                    overlay_text,
                    (30, 50),          # Position: top-left area of the frame.
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,               # Slightly larger font for alert visibility.
                    overlay_color,
                    3,                 # Thicker lines for the alert overlay.
                    cv2.LINE_AA,
                )

                # ── Phase 4 callback ─────────────────────────────────────────
                # Build the event dictionary for the UI shell
                event_dict = {
                    "status": contract_status,                        # Priority-based status string.
                    "avg_EAR": float(avg_ear),                        # Current frame's averaged EAR.
                    "head_pitch_degrees": float(head_pitch_degrees),  # Current head pitch in degrees.
                    "mar": float(mar),                                # Current frame's Mouth Aspect Ratio.
                    "mahalanobis_distance": float(mahal_dist),        # Current Mahalanobis distance.
                    "z_EAR": float(z_ear),                            # Current frame's EAR Z-score.
                    "z_pitch": float(z_pitch),                        # Current frame's pitch Z-score.
                    "window_mean_EAR": float(window_mean_ear),        # Rolling window mean EAR.
                    "closure_frame_counter": int(closure_frame_counter),  # Consecutive low-EAR frames.
                    "yawn_frame_counter": int(yawn_frame_counter),    # Consecutive high-MAR frames.
                    "timestamp": current_time,                        # Unix timestamp of this frame.
                    "closure_frames": int(closure_frame_counter),     # Added for Phase 4 UI
                }

            except Exception:
                # Invalid frame during live monitoring: face not visible, landmarks incomplete,
                # or math error. Silently skip — do not update the rolling window or trigger alerts.
                cv2.putText(
                    normalized_frame,
                    "NO FACE DETECTED",  # Inform the user via overlay that tracking was lost.
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 165, 255),  # BGR orange — warning state, not fatal.
                    2,
                    cv2.LINE_AA,
                )

            if _ui_callback is not None:
                if event_dict is not None:
                    _ui_callback(event_dict, normalized_frame)
            
            if _ui_callback is None and DEBUG_MODE:
                # Display the annotated frame in the OpenCV window.
                cv2.imshow("NeuralFocus Phase 3 - Anomaly Model", normalized_frame)

            # FPS throttling: enforce the 12 FPS upper bound.
            elapsed_loop = time.perf_counter() - loop_start_time
            remaining_loop = FRAME_INTERVAL_SECONDS - elapsed_loop
            if remaining_loop > 0:
                time.sleep(remaining_loop)

            # Explicit frame deletion for privacy — image data is not retained.
            del frame

            # Poll for 'q' keypress to allow clean shutdown.
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break  # Exit the live monitoring loop.

    # ── Cleanup ──────────────────────────────────────────────────────────────
    cap.release()        # Release the webcam hardware to avoid resource locks.
    cv2.destroyAllWindows()  # Close all OpenCV GUI windows cleanly.
    print("NeuralFocus Phase 3 shut down cleanly.")


# ──────────────────────────────────────────────────────────────────────────────
# SCRIPT ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run()


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 DATA CONTRACT (UPDATED with Bug Fix additions)
# ══════════════════════════════════════════════════════════════════════════════
#
# Alert Event Structure:
# ──────────────────────
# On every valid frame during live monitoring, the anomaly model produces a dict
# with the following fields:
#
#   {
#       "status":                 str,    # "FATIGUE_SUSTAINED", "EYES_CLOSED", "YAWN", or "CLEAR"
#       "avg_EAR":                float,  # Current frame's averaged Eye Aspect Ratio
#       "head_pitch_degrees":     float,  # Current frame's head pitch in degrees (0° at rest)
#       "mar":                    float,  # Current frame's Mouth Aspect Ratio
#       "mahalanobis_distance":   float,  # Mahalanobis distance from baseline distribution
#       "z_EAR":                  float,  # Z-score of current EAR vs. baseline
#       "z_pitch":                float,  # Z-score of current pitch vs. baseline
#       "window_mean_EAR":        float,  # Mean EAR across the rolling 150-frame window
#       "closure_frame_counter":  int,    # Consecutive frames with EAR < 0.20
#       "yawn_frame_counter":     int,    # Consecutive frames with MAR > 0.5
#       "timestamp":              float,  # Unix timestamp (time.time()) of this frame
#   }
#
# Status Values:
# ──────────────
#   "FATIGUE_SUSTAINED" — Tier 1: all four conditions met (low EAR + forward droop +
#                         anomalous Mahalanobis + sustained low window EAR)
#   "EYES_CLOSED"       — Tier 2: 10+ consecutive frames with EAR < 0.20 (micro-sleep)
#   "YAWN"              — 15+ consecutive frames with MAR > 0.5
#   "CLEAR"             — No alert conditions active
#
# Recommended Integration Pattern:
# ─────────────────────────────────
# Phase 4's UI shell should import anomaly_model as a module and register a
# callback function that receives this dict on every valid frame:
#
#   from anomaly_model import run_anomaly_model
#
#   def my_ui_callback(event_dict):
#       # Update UI widgets with event_dict fields in real time.
#       # This is called on every valid frame (~12 FPS).
#       pass
#
#   run_anomaly_model(frame_callback=my_ui_callback)
#
# This push-based pattern means the UI updates in real time without polling.
# The callback runs on the same thread as the capture loop, so for heavy UI
# rendering, Phase 4 should use a thread-safe queue to decouple the callback
# from the rendering thread.
#
# Edge Cases Handled:
# ───────────────────
# - If covariance is singular, mahalanobis_distance will be 0.0 and Condition C1
#   is automatically True (Z-score fallback).
# - Invalid frames produce no callback invocation and no rolling window update.
# - Tier 1 cooldown (30s) and Tier 2 cooldown (10s) only suppress the *printed
#   alert block*, not the status field in the callback dict.
# - The EAR threshold is capped at 0.25 to prevent false positives from tight baselines.
# - Head pitch uses cross-product face-normal approach producing ~0° at rest.
# ══════════════════════════════════════════════════════════════════════════════
