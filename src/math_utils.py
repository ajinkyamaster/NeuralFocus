"""Phase 2 math module for NeuralFocus: convert facial landmarks into EAR and head pitch."""  # This module-level scope statement keeps the file narrowly focused on scalar feature extraction.

import math  # The math module provides arctangent and degree conversion for head-pitch estimation.
import time  # Time-based throttling keeps the Phase 2 loop aligned with the Phase 1 capture cadence.

import cv2  # OpenCV remains the display and webcam layer so visual feedback stays identical to Phase 1.
import mediapipe as mp  # MediaPipe provides the pre-trained face landmark model that produces the coordinate stream.
import numpy as np  # NumPy is authorized for scalar square-root and power operations in distance and angle math.

from src.engine import (  # Importing Phase 1 helpers avoids duplicating the landmark extraction contract.
    LEFT_EYE_INDICES,  # These landmark indices are the fixed left-eye feature set from Phase 1 and the EAR paper.
    NOSE_TIP_INDICES,  # The nose tip index is retained for pitch estimation and consistent Phase 1/2 alignment.
    RIGHT_EYE_INDICES,  # These landmark indices are the fixed right-eye feature set from Phase 1 and the EAR paper.
    equalize_frame_luminance,  # Reusing luminance normalization preserves the same pre-inference image conditioning.
    extract_selected_landmarks,  # Reusing extraction logic preserves the exact coordinate contract from Phase 1.
)


TARGET_FPS = 12.0  # The same mid-range frame cadence from Phase 1 is kept so the motion signal remains stable.
FRAME_INTERVAL_SECONDS = 1.0 / TARGET_FPS  # Converting FPS to time enables explicit loop throttling.


def euclidean_distance(point_one, point_two):
    """Return the 3D Euclidean distance between two MediaPipe landmark points."""  # This helper isolates the geometry used repeatedly by EAR and pitch calculations.
    delta_x = point_two.x - point_one.x  # The x-axis delta measures horizontal separation in normalized landmark space.
    delta_y = point_two.y - point_one.y  # The y-axis delta measures vertical separation in normalized landmark space.
    delta_z = point_two.z - point_one.z  # The z-axis delta preserves depth variation from MediaPipe's normalized face geometry.
    squared_sum = np.power(delta_x, 2) + np.power(delta_y, 2) + np.power(delta_z, 2)  # Squaring each axis difference builds the distance norm.
    return float(np.sqrt(squared_sum))  # The square root converts the squared norm into the final Euclidean distance scalar.


def eye_aspect_ratio(eye_points):
    """Compute EAR for one eye from its six landmark points."""  # This function implements the Soukupová & Čech geometric blink ratio exactly.
    p1 = eye_points[0]  # p1 is the outer eye corner, which anchors the horizontal eye width.
    p2 = eye_points[1]  # p2 is the upper outer eyelid landmark, which contributes to the first vertical eyelid gap.
    p3 = eye_points[2]  # p3 is the upper inner eyelid landmark, which contributes to the second vertical eyelid gap.
    p4 = eye_points[3]  # p4 is the inner eye corner, which anchors the opposite horizontal eye width endpoint.
    p5 = eye_points[4]  # p5 is the lower inner eyelid landmark, which pairs with p3 for one vertical gap.
    p6 = eye_points[5]  # p6 is the lower outer eyelid landmark, which pairs with p2 for the other vertical gap.
    vertical_distance_one = euclidean_distance(p2, p6)  # This measures the outer lid opening, which collapses as the eye closes.
    vertical_distance_two = euclidean_distance(p3, p5)  # This measures the inner lid opening, which also collapses under blink closure.
    horizontal_distance = euclidean_distance(p1, p4)  # This measures eye width, which stays comparatively stable across blinks.
    return (vertical_distance_one + vertical_distance_two) / (2.0 * horizontal_distance)  # This ratio normalizes opening against width so closure yields a smaller value.


def compute_head_pitch(nose_tip_point, left_eye_corner_point, right_eye_corner_point):
    """Estimate head pitch from the nose tip relative to the eye-corner midpoint."""  # This function turns a simple facial reference axis into a posture-sensitive angular signal.
    eye_mid_x = (left_eye_corner_point.x + right_eye_corner_point.x) / 2.0  # Averaging the eye corners gives a stable horizontal face reference point.
    eye_mid_y = (left_eye_corner_point.y + right_eye_corner_point.y) / 2.0  # Averaging the eye corners gives a stable vertical face reference point.
    eye_mid_z = (left_eye_corner_point.z + right_eye_corner_point.z) / 2.0  # Averaging the eye corners gives a stable depth reference plane for pitch.
    vertical_offset = nose_tip_point.y - eye_mid_y  # This measures whether the nose drops below the eye plane as posture collapses.
    depth_offset = nose_tip_point.z - eye_mid_z  # This measures forward/backward tilt relative to the eye plane in MediaPipe's 3D face space.
    pitch_radians = math.atan2(vertical_offset, depth_offset)  # atan2 preserves sign and quadrant so forward droop maps cleanly to angle direction.
    return math.degrees(pitch_radians)  # Converting to degrees makes the output directly interpretable for thresholds and logging.


def format_metrics_block(ear_left, ear_right, ear_average, head_pitch_degrees):
    """Build the structured console block that proves the biometric scalars are being computed."""  # A dedicated formatter keeps the logging shape deterministic for later Phase 3 parsing.
    return (
        "----------------------------------------\n"  # This visual separator makes each frame's metrics easy to scan in a terminal.
        "Frame Metrics:\n"  # The heading states the block contains one frame's derived biometric values.
        f"  EAR Left      : {ear_left:.4f}\n"  # Formatting to four decimals gives enough precision for blink dynamics without clutter.
        f"  EAR Right     : {ear_right:.4f}\n"  # Matching precision keeps the two eye signals visually comparable.
        f"  EAR Average   : {ear_average:.4f}\n"  # The averaged EAR is the downstream scalar that Phase 3 will learn from.
        f"  Head Pitch    : {head_pitch_degrees:.2f} degrees\n"  # Degrees are used because they are human-readable and threshold-friendly.
        "----------------------------------------"  # Closing separator frames the output as a complete per-frame metrics unit.
    )


def run_math_engine():
    """Run the webcam loop, compute EAR and head pitch, and display the face mesh overlay."""  # This is the single orchestration entry point for Phase 2 runtime behavior.
    mp_face_mesh = mp.solutions.face_mesh  # Aliasing the Face Mesh solution keeps the repeated model references concise.
    mp_drawing = mp.solutions.drawing_utils  # Drawing utilities are reused so the visualization stays identical to Phase 1.
    mp_drawing_styles = mp.solutions.drawing_styles  # Default styles keep the overlay readable without introducing custom UI code.

    cap = cv2.VideoCapture(0)  # Opening the default webcam keeps the phase on-device and privacy-preserving.
    if not cap.isOpened():  # Early failure prevents null-frame loops when no camera device is available.
        print("ERROR: Unable to open webcam.")  # Clear startup feedback makes hardware issues obvious immediately.
        return  # Returning avoids executing the rest of the loop with an invalid capture handle.

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,  # One face is sufficient for a single-user fatigue monitor and reduces compute overhead.
        refine_landmarks=True,  # Refined landmarks improve the eye-region precision needed for EAR stability.
        min_detection_confidence=0.5,  # A balanced detection threshold keeps runtime responsive without being overly noisy.
        min_tracking_confidence=0.5,  # A balanced tracking threshold stabilizes frame-to-frame landmark continuity.
    ) as face_mesh:  # The context manager guarantees that MediaPipe releases native resources cleanly.
        while True:  # A continuous loop is required because the biometric signals must be refreshed every processed frame.
            loop_start_time = time.perf_counter()  # A high-resolution timer is used to enforce a repeatable frame cadence.

            frame_available, frame = cap.read()  # The frame lives only in RAM so the privacy contract remains intact.
            if not frame_available:  # Camera read failure is expected occasionally and must not crash the loop.
                print("LANDMARK DATA UNAVAILABLE — skipping frame")  # The required message makes the skipped frame explicit.
                continue  # Skipping prevents downstream math from running on invalid image data.

            normalized_frame = equalize_frame_luminance(frame)  # Histogram equalization is reused so the input conditioning matches Phase 1.
            rgb_frame = cv2.cvtColor(normalized_frame, cv2.COLOR_BGR2RGB)  # MediaPipe expects RGB, so OpenCV's BGR frame must be converted.
            rgb_frame.flags.writeable = False  # Marking the array as non-writeable can reduce avoidable memory copies during inference.
            results = face_mesh.process(rgb_frame)  # The pre-trained face mesh model produces the landmark stream used by the math layer.
            rgb_frame.flags.writeable = True  # Restoring writeability keeps the array in a safe state for any later handling.

            try:  # The math below depends on specific landmark indices, so we catch any missing-face or missing-point condition together.
                if not results.multi_face_landmarks:  # No face means no coordinate set, so this is a valid skip condition.
                    raise ValueError("No face detected")  # Raising into the shared handler keeps the failure path uniform.

                primary_face_landmarks = results.multi_face_landmarks[0]  # The first face is used because the system is intentionally single-user.
                selected_landmarks = extract_selected_landmarks(primary_face_landmarks)  # Phase 1's coordinate contract is reused directly here.

                left_eye_points = [selected_landmarks[index] for index in LEFT_EYE_INDICES]  # Ordering is preserved so p1 through p6 map correctly.
                right_eye_points = [selected_landmarks[index] for index in RIGHT_EYE_INDICES]  # The right eye uses the same geometric mapping for symmetry.
                nose_tip_point = selected_landmarks[NOSE_TIP_INDICES[0]]  # The nose tip is the single anchor point for head pitch estimation.

                left_eye_landmark_objects = [primary_face_landmarks.landmark[index] for index in LEFT_EYE_INDICES]  # Landmark objects are needed for coordinate math.
                right_eye_landmark_objects = [primary_face_landmarks.landmark[index] for index in RIGHT_EYE_INDICES]  # The right eye uses the same landmark-object form.
                nose_tip_landmark_object = primary_face_landmarks.landmark[NOSE_TIP_INDICES[0]]  # The nose tip landmark object provides x, y, and z for pitch math.

                ear_left = eye_aspect_ratio(left_eye_landmark_objects)  # The left-eye EAR captures blink closure on the left side of the face.
                ear_right = eye_aspect_ratio(right_eye_landmark_objects)  # The right-eye EAR captures blink closure on the right side of the face.
                ear_average = (ear_left + ear_right) / 2.0  # Averaging both eyes is more robust when one eye is partially occluded or asymmetric.

                head_pitch_degrees = compute_head_pitch(  # Head pitch uses the nose tip relative to the eye plane as the posture signal.
                    nose_tip_landmark_object,  # The nose tip indicates where the central face axis has dropped in vertical space.
                    primary_face_landmarks.landmark[LEFT_EYE_INDICES[0]],  # The left outer eye corner helps define the eye-plane midpoint.
                    primary_face_landmarks.landmark[RIGHT_EYE_INDICES[3]],  # The right outer eye corner helps define the eye-plane midpoint.
                )

                print(format_metrics_block(ear_left, ear_right, ear_average, head_pitch_degrees))  # The structured block verifies both scalar outputs per frame.

                mp_drawing.draw_landmarks(  # Drawing the mesh preserves the visual confirmation from Phase 1.
                    image=normalized_frame,  # The overlay is rendered on the displayed frame so the user can inspect tracking quality.
                    landmark_list=primary_face_landmarks,  # The full landmark list is used because the visual layer is independent of the math layer.
                    connections=mp_face_mesh.FACEMESH_TESSELATION,  # Tessellation provides dense geometry that makes alignment issues easy to spot.
                    landmark_drawing_spec=None,  # Omitting point dots reduces clutter and keeps attention on the face mesh structure.
                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style(),  # The default style keeps the overlay readable.
                )
                cv2.imshow("NeuralFocus Phase 2 - Face Mesh + Metrics", normalized_frame)  # The live window keeps the runtime feedback loop visible.

            except Exception:  # Any missing landmark or invalid geometry condition funnels to one safe recovery path.
                print("LANDMARK DATA UNAVAILABLE — skipping frame")  # The required message makes the recovery behavior explicit.
                cv2.imshow("NeuralFocus Phase 2 - Face Mesh + Metrics", normalized_frame)  # The preview remains open even when metrics cannot be computed.

            elapsed_seconds = time.perf_counter() - loop_start_time  # Elapsed compute time is measured to enforce the target cadence.
            remaining_seconds = FRAME_INTERVAL_SECONDS - elapsed_seconds  # Positive remaining time means we are ahead of the frame budget.
            if remaining_seconds > 0:  # Sleeping only when needed prevents overshooting the requested FPS band.
                time.sleep(remaining_seconds)  # This maintains a stable input rate for the downstream time-series model.

            del frame  # Explicitly deleting the captured frame enforces the privacy rule that image data is not retained.

            key = cv2.waitKey(1) & 0xFF  # Polling keyboard state every loop gives the user a clean exit path.
            if key == ord("q"):  # q is the required shutdown signal for this runtime loop.
                break  # Breaking exits the loop cleanly without leaving the webcam open.

    cap.release()  # Releasing the capture handle frees the camera device for other applications.
    cv2.destroyAllWindows()  # Closing windows removes GUI resources cleanly at shutdown.


if __name__ == "__main__":  # The script guard ensures the module can be imported by future phases without side effects.
    run_math_engine()  # Running the orchestrator here makes the file executable as requested.


# PHASE 3 DATA CONTRACT  # This header marks the exact feature interface that Phase 3 will consume.
# The two scalar values produced per processed frame are avg_EAR (float) and head_pitch_degrees (float).  # Phase 3 will model these as a two-feature time series.
# Rested-user ranges are typically avg_EAR in [0.25, 0.32] and head_pitch_degrees in [-5, +5].  # These ranges define the calm baseline before fatigue emerges.
# Fatigue indicators to be confirmed by Phase 3's baseline model are avg_EAR < 0.20 sustained for > 2 seconds and head_pitch_degrees > +15.  # These thresholds capture blink-like closure and posture collapse.
# Phase 3 will consume the features as [avg_EAR, head_pitch_degrees] on each frame and feed that vector into the anomaly detection model.  # This preserves a compact, privacy-preserving numeric-only interface.