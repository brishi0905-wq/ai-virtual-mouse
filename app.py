from flask import Flask, Response, render_template
import cv2
import autopy
import numpy as np

app = Flask(__name__)
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    min_detection_confidence=0.8,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
wScr, hScr = autopy.screen.size()
pX, pY = 0, 0
smoothening = 7  
print("Camera opened:", cap.isOpened())

import autopy
import numpy as np

wScr, hScr = autopy.screen.size()
pX, pY = 0, 0

def gen_frames():
    global pX, pY

    while True:
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 480))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        lmList = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                h, w, c = frame.shape

                for id, lm in enumerate(hand_landmarks.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([id, cx, cy])

        if len(lmList) != 0:
            x1, y1 = lmList[8][1:]   # index tip
            x2, y2 = lmList[4][1:]   # thumb tip

            # 🔹 Move cursor
            x3 = np.interp(x1, (75, 640 - 75), (0, wScr))
            y3 = np.interp(y1, (75, 480 - 75), (0, hScr))

            cX = pX + (x3 - pX) / smoothening
            cY = pY + (y3 - pY) / smoothening

            autopy.mouse.move(wScr - cX, cY)
            pX, pY = cX, cY

            # 🔹 CLICK WHEN PINCHED
            length = ((x2 - x1)**2 + (y2 - y1)**2) ** 0.5

            if length < 40:
                autopy.mouse.click()


        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)


