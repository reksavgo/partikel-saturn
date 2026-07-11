import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
import math

# =====================================
# BUAT TITIK HURUF
# =====================================

def create_text_points():
    img  = Image.new("L", (800, 300), 0)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 120)
    except:
        font = ImageFont.load_default()
    draw.text((50,  50),  "THANK YOU", fill=255, font=font)
    draw.text((220, 180), "MAND",      fill=255, font=font)
    arr = np.array(img)
    pts = []
    for y in range(1, 299):
        for x in range(1, 799):
            if arr[y, x] > 0:
                if (arr[y-1,x]==0 or arr[y+1,x]==0 or
                    arr[y,x-1]==0 or arr[y,x+1]==0):
                    pts.append((x, y))
    return pts

text_targets = create_text_points()   # list of (x, y)
N = max(len(text_targets), 1800)                  # jumlah partikel = jumlah titik huruf
print("2. N", N)

# =====================================
# BUAT LAYOUT SATURNUS
# Hasilkan tepat N titik: planet + cincin
# dengan rasio planet:cincin = 2:3
# =====================================

def create_saturn_layout(n_total):
    n_planet = (n_total * 2) // 3
    n_ring   = n_total - n_planet

    layout = []   # tiap elemen: dict berisi info target relatif

    # ----- Planet (elips bola pipih) -----
    R_P  = 170    # radius horizontal planet  (besar!)
    RY_P = 0.65   # rasio vertikal (pipih sedikit)
    added = 0
    while added < n_planet:
        ox = random.gauss(0, R_P / 3)
        oy = random.gauss(0, (R_P) / 3)
        if (ox / R_P)**2 + (oy / (R_P * RY_P))**2 <= 1.0:
            layout.append({
                'type'  : 'planet',
                'ox'    : ox,
                'oy'    : oy,
            })
            added += 1

    # ----- Cincin (beberapa band elips) -----
    # Band cincin: r_min=220, r_max=400, tilt vertikal 0.18
    R_MIN, R_MAX = 220, 400
    TILT         = 0.18

    bands = [
    225, 235, 245, 255,
    265, 275, 285, 295,
    305, 315, 325, 335
]

    for _ in range(n_ring):
        angle = random.uniform(0, 2 * math.pi)
        r     = random.choice(bands) + random.uniform(-3, 3)

        layout.append({
            'type'  : 'ring',
            'r'     : r,
            'angle0': angle,
            'speed' : random.uniform(0.006, 0.014),
            'tilt'  : TILT,
        })

    return layout

saturn_layout = create_saturn_layout(N)

# State sudut cincin (diupdate tiap frame)
ring_angle_state = [
    item['angle0'] if item['type'] == 'ring' else 0.0
    for item in saturn_layout
]

# =====================================
# PARTICLE — satu class, satu pool
# =====================================

class Particle:
    def __init__(self):
        self.x  = random.randint(0, 1280)
        self.y  = random.randint(0, 720)
        self.vx = random.uniform(-3, 3)
        self.vy = random.uniform(-3, 3)

    def move_to(self, tx, ty, speed=0.05):
        self.x  += (tx - self.x) * speed
        self.y  += (ty - self.y) * speed
        self.vx  = 0
        self.vy  = 0

    def explode(self):
        self.x  += self.vx
        self.y  += self.vy
        self.vx *= 0.995
        self.vy *= 0.995

    def scatter(self, strength=12):
        self.vx = random.uniform(-strength, strength)
        self.vy = random.uniform(-strength, strength)

    def draw(self, frame):
        x = int(self.x)
        y = int(self.y)
        if 0 <= x < 1280 and 0 <= y < 720:
            cv2.circle(frame, (x+4, y+4), 3, (0,  40,  40),  -1)
            cv2.circle(frame, (x,   y  ), 3, (0, 150, 150),  -1)
            cv2.circle(frame, (x,   y  ), 2, (0, 255, 255),  -1)

# Satu pool partikel untuk semua mode
particles = [Particle() for _ in range(N)]
print("3. Particles created")

# =====================================
# MEDIAPIPE
# =====================================

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

cap = cv2.VideoCapture(1)
print("1. Camera opened")

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

window_name = "THANK YOU MAND + SATURN"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1280, 720)

# =====================================
# GESTURE HELPERS
# =====================================

def is_pinch(hand, w, h):
    tx   = int(hand.landmark[4].x * w)
    ty   = int(hand.landmark[4].y * h)
    ix   = int(hand.landmark[8].x * w)
    iy   = int(hand.landmark[8].y * h)
    dist = math.hypot(tx - ix, ty - iy)
    cx   = (tx + ix) // 2
    cy   = (ty + iy) // 2
    return dist < 40, cx, cy

def is_index_only(hand):
    index_up  = hand.landmark[8].y  < hand.landmark[6].y
    middle_dn = hand.landmark[12].y >= hand.landmark[10].y
    ring_dn   = hand.landmark[16].y >= hand.landmark[14].y
    pinky_dn  = hand.landmark[20].y >= hand.landmark[18].y
    return index_up and middle_dn and ring_dn and pinky_dn

# =====================================
# STATE
# =====================================

MODE          = 'scatter'   # 'scatter' | 'text' | 'saturn'
prev_mode     = 'scatter'
pinch_cx      = 640
pinch_cy      = 360
saturn_cx     = 640
saturn_cy     = 360

# =====================================
# MAIN LOOP
# =====================================
print("4. Before Hands")
with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        success, frame = cap.read()
        print("5. Loop, success =", success)

        if not success:
            continue

        frame  = cv2.flip(frame, 1)
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        new_mode = 'scatter'
        h_fr, w_fr, _ = frame.shape

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                if is_index_only(hand):
                    new_mode  = 'saturn'
                    saturn_cx = int(hand.landmark[8].x * w_fr)
                    saturn_cy = int(hand.landmark[8].y * h_fr)
                else:
                    p, cx, cy = is_pinch(hand, w_fr, h_fr)
                    if p:
                        new_mode  = 'text'
                        pinch_cx  = cx
                        pinch_cy  = cy
                        cv2.circle(frame, (pinch_cx, pinch_cy), 4, (0,255,255), -1)

        # Kalau baru ganti mode, scatter dulu
        if new_mode != MODE and new_mode == 'scatter':
            for p in particles:
                p.scatter(12)

        MODE = new_mode

        # =====================================
        # MODE: TEKS
        # =====================================

        if MODE == 'text':
            for p, (tx, ty) in zip(particles, text_targets):
                p.move_to(pinch_cx - 400 + tx,
                          pinch_cy - 150 + ty,
                          speed=0.04)
            for p in particles:
                p.draw(frame)

        # =====================================
        # MODE: SATURNUS
        # Partikel dibagi: planet (solid) → cincin (orbit)
        # Render urut: cincin belakang → planet → cincin depan
        # =====================================

        elif MODE == 'saturn':
            back_draw   = []
            planet_draw = []
            front_draw  = []

            for i, (p, item) in enumerate(zip(particles, saturn_layout)):
                if item['type'] == 'planet':
                    tx = saturn_cx + item['ox']
                    ty = saturn_cy + item['oy']
                    p.move_to(tx, ty, speed=0.06)
                    planet_draw.append(p)

                else:  # ring
                    ring_angle_state[i] += item['speed']
                    a  = ring_angle_state[i]
                    r  = item['r']
                    tx = saturn_cx + r * math.cos(a)
                    ty = saturn_cy + r * math.sin(a) * item['tilt']
                    p.move_to(tx, ty, speed=0.07)
                    # sin < 0 = cincin di belakang planet (atas elips)
                    if math.sin(a) < 0:
                        back_draw.append(p)
                    else:
                        front_draw.append(p)

            for p in back_draw:
                p.draw(frame)
            for p in planet_draw:
                p.draw(frame)
            for p in front_draw:
                p.draw(frame)

        # =====================================
        # MODE: SCATTER
        # =====================================

        else:
            for p in particles:
                p.explode()
                p.draw(frame)

        # =====================================
        # UI HINT
        # =====================================


        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
