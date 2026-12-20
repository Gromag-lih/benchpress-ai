import os
import uuid
import math
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from flask import Flask, render_template, request, jsonify, send_from_directory, url_for
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "uploads"
RESULT_DIR = ROOT / "static" / "results"
UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"mp4", "mov", "webm", "avi", "m4v"}
MAX_CONTENT_LENGTH = 250 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def angle(a, b, c):
    """Angle ABC in degrees from 2D landmark coordinates."""
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-8:
        return None
    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def point(landmarks, idx, width, height):
    lm = landmarks[idx]
    return (lm.x * width, lm.y * height, lm.visibility)


def analyze_video(input_path, output_path):
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError("Не удалось открыть видео. Попробуйте MP4 или MOV.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Не удалось определить размер видео.")

    out_fps = min(max(fps, 10), 30)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError("Не удалось создать видеоотчёт.")

    # Use whichever side is more visible in each frame.
    side_ids = {
        "left": (mp_pose.PoseLandmark.LEFT_SHOULDER.value,
                 mp_pose.PoseLandmark.LEFT_ELBOW.value,
                 mp_pose.PoseLandmark.LEFT_WRIST.value,
                 mp_pose.PoseLandmark.LEFT_HIP.value),
        "right": (mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
                  mp_pose.PoseLandmark.RIGHT_ELBOW.value,
                  mp_pose.PoseLandmark.RIGHT_WRIST.value,
                  mp_pose.PoseLandmark.RIGHT_HIP.value),
    }
    angles, shoulder_angles, visibility_values = [], [], []
    phase = "top"
    reps = 0
    min_angle = 180.0
    max_angle = 0.0
    frame_i = 0
    sample_every = max(1, int(fps // 15))
    last_overlay = None

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            if frame_i % sample_every != 0:
                if last_overlay is not None:
                    writer.write(last_overlay)
                else:
                    writer.write(frame)
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)
            display = frame.copy()
            elbow_angle = None
            shoulder_angle = None
            confidence = 0.0

            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark
                candidates = []
                for side, ids in side_ids.items():
                    sh, el, wr, hip = [point(lm, idx, width, height) for idx in ids]
                    vis = min(sh[2], el[2], wr[2], hip[2])
                    candidates.append((vis, sh, el, wr, hip))
                confidence, sh, el, wr, hip = max(candidates, key=lambda x: x[0])

                if confidence >= 0.35:
                    elbow_angle = angle(sh, el, wr)
                    # Shoulder angle relative to torso; a 2D approximation only.
                    shoulder_angle = angle(el, sh, hip)
                    if elbow_angle is not None:
                        angles.append(elbow_angle)
                        min_angle = min(min_angle, elbow_angle)
                        max_angle = max(max_angle, elbow_angle)
                        # Bench press repetition heuristic: elbow extends at top,
                        # flexes at bottom, then extends again. Not bar tracking.
                        if phase == "top" and elbow_angle < 115:
                            phase = "bottom"
                        elif phase == "bottom" and elbow_angle > 150:
                            reps += 1
                            phase = "top"
                    if shoulder_angle is not None:
                        shoulder_angles.append(shoulder_angle)

                mp_drawing.draw_landmarks(
                    display, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(111, 227, 223), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(200, 241, 105), thickness=2, circle_radius=2),
                )

            cv2.rectangle(display, (12, 12), (390, 118), (12, 20, 30), -1)
            cv2.putText(display, "BENCHPRESS AI / ANALYSIS", (25, 38), cv2.FONT_HERSHEY_SIMPLEX, .55, (200, 241, 105), 2)
            cv2.putText(display, f"REPETITIONS: {reps}", (25, 69), cv2.FONT_HERSHEY_SIMPLEX, .7, (245, 248, 252), 2)
            if elbow_angle is not None:
                cv2.putText(display, f"ELBOW ANGLE: {elbow_angle:.0f} deg", (25, 98), cv2.FONT_HERSHEY_SIMPLEX, .55, (111, 227, 223), 2)
            else:
                cv2.putText(display, "POSE NOT DETECTED", (25, 98), cv2.FONT_HERSHEY_SIMPLEX, .55, (80, 190, 255), 2)
            writer.write(display)
            last_overlay = display

    cap.release()
    writer.release()

    avg_angle = float(np.mean(angles)) if angles else None
    min_value = float(min_angle) if angles else None
    max_value = float(max_angle) if angles else None
    avg_shoulder = float(np.mean(shoulder_angles)) if shoulder_angles else None

    # These are descriptive observations, not medical or safety verdicts.
    observations = []
    if not angles:
        observations.append(("low", "Не удалось устойчиво распознать локоть и запястье. Переснимите видео сбоку или под углом около 45°, чтобы верхняя часть тела была видна целиком."))
    else:
        observations.append(("info", f"Средний 2D-угол локтевого сустава в распознанных кадрах: {avg_angle:.0f}°."))
        if min_value is not None and min_value < 45:
            observations.append(("warn", "На части кадров угол локтя был очень мал. Проверьте разметку и амплитуду движения вручную: ракурс камеры может искажать оценку."))
        else:
            observations.append(("info", "Алгоритм выделил движение локтя. Сопоставьте разметку с исходным видео — это автоматическая оценка по 2D-кадрам."))
        if avg_shoulder is not None:
            observations.append(("info", f"Средний угол плечо–локоть–бедро (2D-проекция): {avg_shoulder:.0f}°. Это геометрический ориентир, а не клиническая оценка."))

    duration = frame_count / fps if fps else 0
    return {
        "reps": reps,
        "frames": frame_count,
        "duration": round(duration, 1),
        "fps": round(fps, 1),
        "avg_elbow": round(avg_angle, 1) if avg_angle is not None else None,
        "min_elbow": round(min_value, 1) if min_value is not None else None,
        "max_elbow": round(max_value, 1) if max_value is not None else None,
        "avg_shoulder": round(avg_shoulder, 1) if avg_shoulder is not None else None,
        "observations": [{"level": level, "text": msg} for level, msg in observations],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "video" not in request.files:
        return jsonify(error="Выберите видеофайл."), 400
    file = request.files["video"]
    if not file or file.filename == "":
        return jsonify(error="Выберите видеофайл."), 400
    if not allowed_file(file.filename):
        return jsonify(error="Поддерживаются MP4, MOV, WEBM, AVI и M4V."), 400

    safe_name = secure_filename(file.filename)
    job_id = uuid.uuid4().hex
    source_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
    result_name = f"{job_id}_analysis.mp4"
    result_path = RESULT_DIR / result_name
    file.save(source_path)

    try:
        report = analyze_video(source_path, result_path)
        report["video_url"] = url_for("static", filename=f"results/{result_name}")
        return jsonify(report)
    except Exception as exc:
        if result_path.exists():
            result_path.unlink(missing_ok=True)
        return jsonify(error=str(exc)), 500
    finally:
        source_path.unlink(missing_ok=True)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Файл слишком большой. Максимальный размер — 250 МБ."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
