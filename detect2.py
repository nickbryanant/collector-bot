import cv2
import numpy as np
import serial
import time
import math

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
        return
    last_command = cmd
    if bt is None:
        connect_bt()
    try:
        bt.write(cmd.encode())
        print(f"📤 {cmd}")
    except:
        connect_bt()

# =============================
# CAMERA SETUP
# =============================
cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_EXPOSURE, -6)

# =============================
# ARUCO SETUP
# =============================
aruco = cv2.aruco
dict_aruco = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
params = aruco.DetectorParameters()
params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
detector = aruco.ArucoDetector(dict_aruco, params)

ROBOT_MARKER_ID = 0      # ✅ Robot's marker
HOME_MARKER_ID = 23      # ✅ Home/target marker (used only after 80s)
GO_BACK_AFTER = 80.0     # seconds
HOME_PROXIMITY_THRESHOLD = 50  # pixels - stop when this close to home

# =============================
# TURNING PRECISION SETTINGS 🔴 CHANGED: Added this section
# =============================
MAX_ANGLE_FORWARD = 25   # 🔴 CHANGED: Increased from 10 to 25 degrees
CUBE_COLLECT_DISTANCE = 60  # 🔴 CHANGED: Added cube collection distance

# =============================
# STATE
# =============================
running = False
match_start_time = None
paused_time = 0.0         # total paused duration
pause_start_time = None
state = "NORMAL"          # NORMAL | GO_BACK | AT_HOME
frame_idx = 0

print("▶ SPACE = START / PAUSE")
print("❌ Q = QUIT")

# =============================
# MAIN LOOP
# =============================
while True:
    frame_idx += 1
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        break

    key = cv2.waitKey(1) & 0xFF

    # ---- START / PAUSE ----
    if key == ord(' '):
        running = not running
        if running:
            if match_start_time is None:
                match_start_time = time.time()
            elif pause_start_time is not None:
                paused_time += time.time() - pause_start_time
                pause_start_time = None
        else:
            pause_start_time = time.time()
            send_command("S")

    if key == ord('q'):
        break

    # ---- STATUS & TIMER ----
    if match_start_time:
        elapsed = time.time() - match_start_time - paused_time
        if elapsed > GO_BACK_AFTER and state == "NORMAL":
            state = "GO_BACK"
    else:
        elapsed = 0.0

    cv2.putText(frame, f"STATE: {state}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    cv2.putText(frame, f"TIME: {elapsed:05.1f}s", (20,80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    cv2.putText(frame, f"FORWARD ANGLE: <{MAX_ANGLE_FORWARD}°", (20,120),  # 🔴 CHANGED: Added this display
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    if not running:
        cv2.imshow("Robot Vision", frame)
        continue

    # =============================
    # RED CUBE DETECTION (ONLY IN NORMAL STATE)
    # =============================
    cubes = []
    if state == "NORMAL":  # Only detect cubes when in NORMAL state
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0,110,50])
        upper_red1 = np.array([10,255,255])
        lower_red2 = np.array([170,110,50])
        upper_red2 = np.array([180,255,255])
        mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.GaussianBlur(mask, (7,7), 0)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((4,4), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 100:
                continue
            x,y,w,h = cv2.boundingRect(cnt)
            aspect = w/h if h else 0
            if aspect < 0.6 or aspect > 1.8:
                continue
            cx, cy = x+w//2, y+h//2
            cubes.append((cx,cy))
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),2)

    # =============================
    # ARUCO DETECTION (CORRECTED)
    # =============================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    
    # Initialize variables
    robot_center = None
    robot_front = None
    home_center = None
    
    if ids is not None:
        for i, marker_id in enumerate(ids.flatten()):
            pts = corners[i][0]
            
            # ✅ ONLY ID 0 is used for robot position and orientation
            if marker_id == ROBOT_MARKER_ID:
                robot_center = (int((pts[0][0]+pts[2][0])/2), int((pts[0][1]+pts[2][1])/2))
                robot_front = (int((pts[0][0]+pts[1][0])/2), int((pts[0][1]+pts[1][1])/2))
            
            # ✅ HOME MARKER (ID 23)
            elif marker_id == HOME_MARKER_ID:
                home_center = (int(pts[:,0].mean()), int(pts[:,1].mean()))
                # Visualize home marker
                color = (0, 255, 255) if state == "GO_BACK" else (200, 200, 200)
                cv2.polylines(frame,[pts.astype(int)],True,color,3)
                cv2.putText(frame, f"HOME", 
                           (int(pts[:,0].mean())-20, int(pts[:,1].mean())-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw all detected markers
        aruco.drawDetectedMarkers(frame, corners)

    # =============================
    # MOVEMENT LOGIC
    # =============================
    command = None
    target = None
    
    # If we've reached home, stop completely
    if state == "AT_HOME":
        send_command("S")
        cv2.putText(frame, "AT HOME - STOPPED", (frame.shape[1]//2 - 150, frame.shape[0]//2),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    
    elif robot_center and robot_front:
        # Check if robot has reached home (in GO_BACK state)
        if state == "GO_BACK" and home_center:
            distance_to_home = np.hypot(home_center[0] - robot_center[0], 
                                       home_center[1] - robot_center[1])
            
            # If close enough to home, transition to AT_HOME state
            if distance_to_home < HOME_PROXIMITY_THRESHOLD:
                state = "AT_HOME"
                send_command("S")
                print("🏠 Robot has reached home! Stopping.")
            else:
                # Still going to home
                target = home_center
                # Draw line to home marker
                cv2.line(frame, robot_center, target, (0, 255, 255), 2)
                cv2.putText(frame, "GOING HOME", (robot_center[0]+10, robot_center[1]),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Display distance to home
                cv2.putText(frame, f"Dist: {distance_to_home:.0f}px", 
                           (robot_center[0]+10, robot_center[1]+30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # In NORMAL state, go to closest cube
        elif state == "NORMAL" and cubes:
            target = min(cubes, key=lambda c: np.hypot(c[0]-robot_center[0], c[1]-robot_center[1]))
            # Draw line to tracked cube
            cv2.line(frame, robot_center, target, (0, 255, 0), 2)
            
            # 🔴 CHANGED: Added distance display to cube
            cube_distance = np.hypot(target[0]-robot_center[0], target[1]-robot_center[1])
            cv2.putText(frame, f"Dist to cube: {cube_distance:.0f}px", 
                       (robot_center[0]+10, robot_center[1]+60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 🔴 CHANGED: Check if cube is close enough to "eat"
            if cube_distance < CUBE_COLLECT_DISTANCE:
                cv2.putText(frame, "CLOSE TO CUBE!", (target[0]-50, target[1]-30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Calculate movement command if we have a target (and not AT_HOME)
        if target and state != "AT_HOME":
            target_vec = np.array([target[0]-robot_center[0], target[1]-robot_center[1]])
            front_vec = np.array([robot_front[0]-robot_center[0], robot_front[1]-robot_center[1]])
            
            denom = np.linalg.norm(front_vec) * np.linalg.norm(target_vec)
            if denom > 0:
                dot = np.dot(front_vec, target_vec)
                angle = np.degrees(np.arccos(np.clip(dot/denom, -1, 1)))
                cross = front_vec[0]*target_vec[1] - front_vec[1]*target_vec[0]
                
                # 🔴 CHANGED: Less precise control - increased angle threshold
                if angle < MAX_ANGLE_FORWARD:  # 🔴 CHANGED: Using variable instead of hardcoded 10
                    command = "F"
                elif cross > 0:
                    command = "R"
                else:
                    command = "L"
                
                # 🔴 CHANGED: Display the actual angle for debugging
                cv2.putText(frame, f"Angle: {angle:.1f}°", 
                           (robot_center[0]+10, robot_center[1]+90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Send command if determined (and not AT_HOME)
    if command and state != "AT_HOME":
        send_command(command)
    elif running and state != "AT_HOME":  # If running but no command, stop (unless at home)
        send_command("S")

    # Display robot info if detected
    if robot_center:
        cv2.circle(frame, robot_center, 8, (0, 255, 0), -1)  # Green center
        cv2.circle(frame, robot_front, 5, (255, 0, 0), -1)   # Blue front
        cv2.line(frame, robot_center, robot_front, (255, 0, 0), 2)  # Orientation line
        cv2.putText(frame, f"ROBOT ID:{ROBOT_MARKER_ID}", 
                   (robot_center[0]+10, robot_center[1]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Robot Vision", frame)

# =============================
# CLEANUP
# =============================
send_command("S")
cap.release()
cv2.destroyAllWindows()
if bt:
    bt.close()