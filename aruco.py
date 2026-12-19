import cv2
import cv2.aruco as aruco
import numpy as np

# =============================
# CONFIG
# =============================
MARKER_ID = 23
MARKER_SIZE = 300      # black marker size (px)
BORDER_SIZE = 80       # white border size (px)
TOTAL_SIZE = MARKER_SIZE + 2 * BORDER_SIZE

# =============================
# CREATE MARKER
# =============================
dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
marker = aruco.generateImageMarker(dictionary, MARKER_ID, MARKER_SIZE)

# Create white canvas
canvas = np.ones((TOTAL_SIZE, TOTAL_SIZE), dtype=np.uint8) * 255

# Paste marker in center
canvas[
    BORDER_SIZE:BORDER_SIZE+MARKER_SIZE,
    BORDER_SIZE:BORDER_SIZE+MARKER_SIZE
] = marker

# Save
filename = "opponent_field_marker_ID23_white_border.png"
cv2.imwrite(filename, canvas)

print(f"✅ Marker saved as {filename}")
