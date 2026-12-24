from flask import Flask, render_template, Response
import cv2
import time
from ultralytics import YOLO

app = Flask(__name__)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Webcam
camera = None

human_start_time = None
ALERT_TIME = 120


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/features")
def features():
    return render_template("features.html")


@app.route("/map")
def map_page():
    return render_template("map.html")


@app.route("/sos")
def sos():
    return render_template("sos.html")


@app.route("/monitor")
def monitor():
    return render_template("monitor.html")


def generate_frames():

    global camera, human_start_time

    camera = cv2.VideoCapture(0)

    while camera.isOpened():

        success, frame = camera.read()

        if not success:
            break

        results = model(frame, verbose=False)

        human_detected = False

        for result in results:

            for box in result.boxes:

                cls = int(box.cls[0])

                if cls == 0:

                    human_detected = True

                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0]
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        "HUMAN ON TRACK",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

        if human_detected:

            if human_start_time is None:
                human_start_time = time.time()

            elapsed = time.time() - human_start_time

            cv2.putText(
                frame,
                f"Time: {int(elapsed)} sec",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            if elapsed >= ALERT_TIME:
                cv2.putText(
                    frame,
                    "WARNING: HUMAN DETECTED!",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

        else:
            human_start_time = None

        ret, buffer = cv2.imencode(".jpg", frame)

        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes +
            b"\r\n"
        )

    if camera is not None:
        camera.release()
        camera = None


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


if __name__ == "__main__":
    app.run(debug=True, threaded=True)