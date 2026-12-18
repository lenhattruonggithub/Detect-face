from flask import Flask, render_template, Response
import cv2
import os
import mediapipe as mp  # Thêm Mediapipe

app = Flask(__name__)
camera = None

# Khởi tạo Mediapipe cho nhận diện khuôn mặt
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils


def gen_frames():
    global camera
    with mp_face_detection.FaceDetection(
            min_detection_confidence=0.7) as face_detection:  # Sử dụng Mediapipe FaceDetection
        while True:
            if camera is None or not camera.isOpened():
                break
            success, frame = camera.read()
            if not success:
                break
            else:
                # Chuyển đổi hình ảnh sang không gian màu RGB cho Mediapipe
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Xử lý nhận diện khuôn mặt
                results = face_detection.process(frame_rgb)

                # Nếu phát hiện khuôn mặt
                if results.detections:
                    for detection in results.detections:
                        # Vẽ hình chữ nhật xung quanh khuôn mặt và các điểm mốc
                        mp_drawing.draw_detection(frame, detection)

                # Mã hóa lại khung hình thành định dạng JPEG để phát video
                ret, buffer = cv2.imencode('.jpg', frame)
                frame = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    global camera
    if camera is not None and camera.isOpened():
        return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
    else:
        return "Camera is not on", 400


@app.route('/camera_on')
def camera_on():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
    if camera.isOpened():
        return "Camera turned ON"
    else:
        return "Failed to turn ON the camera", 500


@app.route('/camera_off')
def camera_off():
    global camera
    if camera is not None and camera.isOpened():
        camera.release()
        camera = None
        return "Camera turned OFF"
    return "Camera is already off", 400


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
