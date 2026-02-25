import cv2
import mediapipe as mp
import numpy as np
import time

# ─── MediaPipe Init ───────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, 
                       min_tracking_confidence=0.6)

mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# ─── Couleurs BGR ─────────────────────────────────────────────────────────────
CYAN  = (255, 255,   0)
PINK  = (180,   0, 255)
WHITE = (255, 255, 255)
RED   = (  0,   0, 220)

# ─── Gradient cache ───────────────────────────────────────────────────────────
_gradient_cache = {}

def get_gradient(h, w):
    key = (h, w)
    if key not in _gradient_cache:
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        xs = np.linspace(0, 1, w)
        overlay[:, :, 0] = (255 * (1 - xs) + 180 * xs).astype(np.uint8)
        overlay[:, :, 1] = (255 * (1 - xs)).astype(np.uint8)
        overlay[:, :, 2] = (255 * xs).astype(np.uint8)
        _gradient_cache[key] = overlay
    return _gradient_cache[key]

# ─── Fonctions Utilitaires ────────────────────────────────────────────────────
def count_fingers(lm):
    FINGER_TIPS = [8, 12, 16, 20]
    FINGER_MCP  = [6, 10, 14, 18]
    count = 0
    for tip, mcp in zip(FINGER_TIPS, FINGER_MCP):
        if lm[tip].y < lm[mcp].y: count += 1
    if lm[4].x > lm[3].x: count += 1
    return count

# ─── Nouveau : Dessin du Target Lock & Scanner Localisé ──────────────────────
def draw_face_hud(frame, results_face, mode):
    if not results_face.detections:
        return

    for detection in results_face.detections:
        bboxC = detection.location_data.relative_bounding_box
        ih, iw, _ = frame.shape
        x, y, w_box, h_box = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                             int(bboxC.width * iw), int(bboxC.height * ih)
        
        center = (x + w_box // 2, y + h_box // 2)

        if mode == "SCANNER":
            # --- EFFET SCANNER LOCALISÉ ---
            t = (cv2.getTickCount() / cv2.getTickFrequency())
            # Cercles tournants
            radius = int(w_box * 0.8)
            cv2.circle(frame, center, radius, CYAN, 1, cv2.LINE_AA)
            # Arc de cercle animé
            angle = int(t * 200) % 360
            cv2.ellipse(frame, center, (radius+5, radius+5), 0, angle, angle+60, PINK, 2)
            
            # Data de scan factice
            cv2.putText(frame, "ANALYZING BIOMETRICS...", (x + w_box + 10, y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, CYAN, 1)
            cv2.putText(frame, f"ID_MATCH: {int(detection.score[0]*100)}%", (x + w_box + 10, y + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)
            cv2.line(frame, (x + w_box, y), (x + w_box + 5, y), WHITE, 1)
        
        else:
            # --- MODE NORMAL / LOCKDOWN ---
            color = RED if mode == "LOCKDOWN" else PINK
            label = "THREAT" if mode == "LOCKDOWN" else "TARGET"
            
            # Cadre minimaliste
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), color, 1)
            cv2.putText(frame, f"[{label}_LOCKED]", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

# ─── Filtre principal ─────────────────────────────────────────────────────────
def apply_cyber_overlay(frame, mode="NORMAL"):
    h, w, _ = frame.shape
    b, g, r = cv2.split(frame)
    r = cv2.addWeighted(r, 0.75, b, 0.25, 0)
    g = cv2.addWeighted(g, 0.85, b, 0.15, 0)
    frame_color = cv2.merge((b, g, r))

    if mode == "LOCKDOWN":
        lock_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        lock_overlay[:, :] = (0, 0, 180)
        frame_color = cv2.addWeighted(frame_color, 1.0, lock_overlay, 0.30, 0)
    else:
        # En mode SCANNER ou NORMAL, on garde le gradient bleuté standard
        gradient = get_gradient(h, w)
        frame_color = cv2.addWeighted(frame_color, 1.0, gradient, 0.18, 0)

    # Ligne de scan globale
    scan_y = int((cv2.getTickCount() / cv2.getTickFrequency() * 100) % h)
    cv2.line(frame_color, (0, scan_y), (w, scan_y), (255, 255, 255), 1)

    return frame_color

# ─── Main loop ────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
current_mode = "NORMAL"
last_fingers = 1

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results_hands = hands.process(rgb_frame)
    results_face = face_detection.process(rgb_frame)

    if results_hands.multi_hand_landmarks:
        for hand_landmarks in results_hands.multi_hand_landmarks:
            fingers = count_fingers(hand_landmarks.landmark)
            last_fingers = fingers
            
            if fingers == 0: current_mode = "LOCKDOWN"
            elif fingers >= 4: current_mode = "SCANNER"
            else: current_mode = "NORMAL"

            # Petit viseur sur l'index
            lm = hand_landmarks.landmark
            ix, iy = int(lm[8].x * w), int(lm[8].y * h)
            cv2.drawMarker(frame, (ix, iy), WHITE, cv2.MARKER_CROSS, 20, 1)

    # Dessin du HUD sur le visage (Normal ou Scan localisé)
    draw_face_hud(frame, results_face, current_mode)

    # Application du rendu
    output = apply_cyber_overlay(frame, mode=current_mode)

    # HUD Fixe
    status_color = RED if current_mode == "LOCKDOWN" else CYAN
    cv2.putText(output, f"SYS_STATUS: {current_mode}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

    # Glow final
    glow = cv2.GaussianBlur(output, (11, 11), 0)
    final_render = cv2.addWeighted(output, 0.8, glow, 0.4, 0)

    cv2.imshow("Cyber HUD V5 - Facial Scanner", final_render)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()