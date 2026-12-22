"""
Filter Portal - hand-tracking "portal" that applies a filter inside the
quadrilateral you make with both hands.

Install:  pip install opencv-python mediapipe==0.10.14 numpy
Run:      python cam_filter.py
Keys:     q / ESC = quit, n = next filter (manual)
Gesture:  close one hand (all fingers together) = next filter
"""
import math
import time

import cv2
import mediapipe as mp
import numpy as np

# ----------------------------------------------------------------------------
# 1. FILTERS  (each takes a BGR frame and returns a BGR frame)
# ----------------------------------------------------------------------------
def f_gray(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def f_thermal(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(g, cv2.COLORMAP_JET)


def f_negative(img):
    return cv2.bitwise_not(img)


def f_pixel(img, block=18):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // block), max(1, h // block)),
                       interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def f_purple(img):
    tint = np.full_like(img, (200, 40, 150))          # BGR purple
    return cv2.addWeighted(img, 0.45, tint, 0.55, 0)


def f_sepia(img):
    k = np.array([[0.131, 0.534, 0.272],
                  [0.168, 0.686, 0.349],
                  [0.189, 0.769, 0.393]])
    return np.clip(cv2.transform(img, k), 0, 255).astype(np.uint8)


FILTERS = [
    ("Grayscale", f_gray),
    ("Thermal", f_thermal),
    ("Pixelate", f_pixel),
    ("Negative", f_negative),
    ("Purple glass", f_purple),
    ("Sepia", f_sepia),
]

# ----------------------------------------------------------------------------
# 2. HAND HELPERS
# ----------------------------------------------------------------------------
THUMB_TIP, INDEX_TIP = 4, 8
FINGER_TIPS = [4, 8, 12, 16, 20]
WRIST, MIDDLE_MCP = 0, 9


def to_px(landmark, w, h):
    return int(landmark.x * w), int(landmark.y * h)


def all_fingers_together(points):
    """True when every fingertip is close to the centre of the fingertips
    (a closed fist / pinched hand), scaled by the size of the hand."""
    tips = [points[i] for i in FINGER_TIPS]
    cx = sum(p[0] for p in tips) / 5
    cy = sum(p[1] for p in tips) / 5
    hand_size = math.dist(points[WRIST], points[MIDDLE_MCP])
    return all(math.dist(p, (cx, cy)) < hand_size * 0.6 for p in tips)


def portal_corners(hands_px):
    """Build 4 corners from thumb + index tip of each hand.
    Hands are sorted left->right and each pair top->bottom so the polygon
    goes TL, BL, BR, TR (no bow-tie unless the hands really cross)."""
    hands = sorted(hands_px, key=lambda p: p[WRIST][0])
    left, right = hands[0], hands[1]

    l_pts = sorted([left[THUMB_TIP], left[INDEX_TIP]], key=lambda p: p[1])
    r_pts = sorted([right[THUMB_TIP], right[INDEX_TIP]], key=lambda p: p[1])

    tl, bl = l_pts
    tr, br = r_pts
    return np.array([tl, bl, br, tr], dtype=np.int32)


# ----------------------------------------------------------------------------
# 3. MAIN LOOP
# ----------------------------------------------------------------------------
def main():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # CAP_DSHOW = Windows. Remove on Mac/Linux.
    if not cap.isOpened():
        print("Could not open the camera.")
        return

    filter_idx = 0
    last_switch = 0.0
    was_closed = False
    SWITCH_COOLDOWN = 1.0   # seconds between gesture switches

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("The camera did not return any image.")
            break

        frame = cv2.flip(frame, 1)                 # mirror view
        h, w = frame.shape[:2]

        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hands_px = []
        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                hands_px.append([to_px(lm, w, h) for lm in hand.landmark])

        # --- gesture: closed hand -> next filter (once per close)
        now = time.time()
        closed = any(all_fingers_together(p) for p in hands_px)
        if closed and not was_closed and now - last_switch > SWITCH_COOLDOWN:
            filter_idx = (filter_idx + 1) % len(FILTERS)
            last_switch = now
        was_closed = closed

        # --- portal: needs both hands
        name, fn = FILTERS[filter_idx]
        if len(hands_px) == 2:
            corners = portal_corners(hands_px)

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [corners], 255)

            filtered = fn(frame)
            frame = np.where(mask[..., None] == 255, filtered, frame)
            cv2.polylines(frame, [corners], True, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, f"Filter: {name}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Filter Portal", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("n"):
            filter_idx = (filter_idx + 1) % len(FILTERS)

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()