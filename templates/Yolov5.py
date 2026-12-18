from flask import Flask, render_template, Response
import cv2
import os
import torch  # Thêm YOLOv5
import numpy as np

app = Flask(__name__)
camera = None

# Khởi tạo model YOLOv5 cho nhận diện khuôn mặt
model = torch.hub.load('ultralytics/yolov5', 'custom', path='path/to/your/face-detection-model.pt')

def gen_frames():
    global camera
    while True:
        if camera is None or not camera.isOpened():
            break
        success, frame = camera.read()
        if not success:
            break
        else:
            # Chuyển đổi hình ảnh sang không gian màu RGB cho YOLOv5
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Nhận diện khuôn mặt bằng YOLOv5
            results = model(frame_rgb)

            # Vẽ hình chữ nhật xung quanh khuôn mặt
            for detection in results.xyxy[0].numpy():  # results.xyxy[0] chứa tọa độ bbox
                x1, y1, x2, y2, confidence, cls = detection
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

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
