import cv2
import mediapipe as mp
import numpy as np

# Guitar tuning (low E to high E)
OPEN_STRINGS = ["E", "A", "D", "G", "B", "E"]

NOTES = ["C", "C#", "D", "D#", "E", "F",
         "F#", "G", "G#", "A", "A#", "B"]

def get_note(open_note, fret):
    index = NOTES.index(open_note)
    return NOTES[(index + fret) % 12]

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(1)

# Global variables for drawing
drawing = False
region_selected = False
ix, iy = -1, -1
x_start, y_start, x_end, y_end = 0, 0, 0, 0

def draw_rectangle(event, x, y, flags, param):
    global ix, iy, drawing, region_selected
    global x_start, y_start, x_end, y_end

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        region_selected = False
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            x_start, y_start = ix, iy
            x_end, y_end = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        region_selected = True
        x_start, y_start = ix, iy
        x_end, y_end = x, y

cv2.namedWindow("Guitar Tracker")
cv2.setMouseCallback("Guitar Tracker", draw_rectangle)

num_strings = 6
num_frets = 12

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    detected_note = ""

    # Draw current selection box (while dragging or locked)
    if drawing or region_selected:
        cv2.rectangle(frame,
                      (x_start, y_start),
                      (x_end, y_end),
                      (0, 255, 0), 2)

    if region_selected:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            handLms = results.multi_hand_landmarks[0]

            # Index fingertip
            x = int(handLms.landmark[8].x * w)
            y = int(handLms.landmark[8].y * h)

            cv2.circle(frame, (x, y), 10, (0, 0, 255), -1)

            # Normalize rectangle coordinates
            xs = min(x_start, x_end)
            xe = max(x_start, x_end)
            ys = min(y_start, y_end)
            ye = max(y_start, y_end)

            if xs < x < xe and ys < y < ye:

                string_height = (ye - ys) / num_strings
                string_index = int((y - ys) / string_height)

                fret_width = (xe - xs) / num_frets
                fret_index = int((x - xs) / fret_width)

                if 0 <= string_index < 6 and 0 <= fret_index < 12:
                    open_note = OPEN_STRINGS[5 - string_index]
                    detected_note = get_note(open_note, fret_index)

    cv2.putText(frame, f"Note: {detected_note}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (255, 0, 0),
                3)

    cv2.imshow("Guitar Tracker", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r'):
        region_selected = False

cap.release()
cv2.destroyAllWindows()