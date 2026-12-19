import cv2
import numpy as np
import math
import serial
import time

# =============================
# BLUETOOTH SETUP (HC-05)
# =============================
bt = None
last_command = None

def connect_bt():
    global bt
    try:
        bt = serial.Serial("COM6", 9600, timeout=1)
        print("✅ Connected to HC-05 on COM6")
    except:
        bt = None
        print("❌ Could not connect to HC-05!")
        time.sleep(1)

connect_bt()

def send_command(cmd):
    global last_command, bt

    if cmd == last_command:
        return  # avoid spamming

    last_command = cmd

    if bt is None:
        connect_bt()

    if bt is not None:
        try:
            bt.write(cmd.encode())
            print(f"📤 Sent: {cmd}")
        except:
            print("⚠️ Bluetooth error")
            connect_bt()


# =============================
# CAMERA SETUP
# =============================
cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_EXPOSURE, -6)
cap.set(cv2.CAP_PROP_SHARPNESS, 3)


# =============================
# ARUCO SETUP
# =============================
aruco = cv2.aruco
dict_aruco = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
params = aruco.DetectorParameters()
params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
detector = aruco.ArucoDetector(dict_aruco, params)

last_corners = None

# =============================
# START / PAUSE CONTROL
# =============================
running = False   # algorithm state

print("▶ Press SPACE to START / PAUSE")
print("❌ Press Q to quit")


# =============================
# MAIN LOOP
# =============================
while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        break

    key = cv2.waitKey(1) & 0xFF

    # TOGGLE RUN / PAUSE
    if key == ord(' '):
        running = not running
        state = "RUNNING" if running else "PAUSED"
        print(f"🔄 State: {state}")

        if not running:
            send_command("S")  # STOP robot when paused

    # QUIT
    if key == ord('q'):
        break

    # DISPLAY STATUS
    status_text = "RUNNING" if running else "PAUSED"
    status_color = (0,255,0) if running else (0,0,255)
    cv2.putText(frame, status_text, (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)

    # =============================
    # IF PAUSED → SHOW CAMERA ONLY
    # =============================
    if not running:
        cv2.imshow("Robot Vision", frame)
        continue

    # =============================
    # RED CUBE DETECTION
    # =============================
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_red1 = np.array([0,110,50])
    upper_red1 = np.array([10,255,255])
    lower_red2 = np.array([170,110,50])
    upper_red2 = np.array([180,255,255])

    mask = cv2.inRange(hsv, lower_red1, upper_red1) + \
           cv2.inRange(hsv, lower_red2, upper_red2)

    mask = cv2.GaussianBlur(mask, (7,7), 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((4,4), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cubes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:
            continue

        x,y,w,h = cv2.boundingRect(cnt)
        aspect = w / h if h > 0 else 0

        if aspect > 1.8 or aspect < 0.6:
            continue
        if w < 12 or h < 12:
            continue

        cx, cy = x + w//2, y + h//2
        cubes.append((cx,cy))

        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),2)
        cv2.circle(frame,(cx,cy),5,(0,0,255),-1)

    # =============================
    # ARUCO DETECTION
    # =============================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)

    if corners:
        last_corners = corners
    else:
        corners = last_corners

    aruco_center = None
    aruco_front = None

    if corners and len(corners) > 0:
        pts = corners[0][0]

        aruco.drawDetectedMarkers(frame, corners)

        aruco_center = (
            int((pts[0][0]+pts[2][0])/2),
            int((pts[0][1]+pts[2][1])/2)
        )
        aruco_front = (
            int((pts[0][0]+pts[1][0])/2),
            int((pts[0][1]+pts[1][1])/2)
        )

        cv2.circle(frame, aruco_center, 6, (255,0,0), -1)
        cv2.circle(frame, aruco_front, 6, (0,255,255), -1)

    # =============================
    # MOVEMENT DECISION
    # =============================
    if aruco_center and aruco_front and cubes:
        cube = min(cubes, key=lambda c: np.hypot(c[0]-aruco_center[0], c[1]-aruco_center[1]))

        front_vec = np.array([aruco_front[0]-aruco_center[0],
                              aruco_front[1]-aruco_center[1]])
        cube_vec  = np.array([cube[0]-aruco_center[0],
                              cube[1]-aruco_center[1]])

        dot = np.dot(front_vec, cube_vec)
        denom = np.linalg.norm(front_vec) * np.linalg.norm(cube_vec)
        angle = np.degrees(np.arccos(dot/denom))
        cross = front_vec[0]*cube_vec[1] - front_vec[1]*cube_vec[0]

        if angle < 25:
            command = "F"
        else:
            command = "R" if cross > 0 else "L"

        send_command(command)

        cv2.line(frame, aruco_center, cube, (0,255,0), 2)
        cv2.putText(frame, f"CMD: {command}", (50,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Robot Vision", frame)


# =============================
# CLEANUP
# =============================
send_command("S")
cap.release()
cv2.destroyAllWindows()
if bt:
    bt.close()
