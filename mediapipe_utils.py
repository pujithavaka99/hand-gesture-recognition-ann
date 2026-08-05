import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ==========================================================
# MEDIAPIPE MODELS
# ==========================================================

# Image mode
image_hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

# Webcam mode
video_hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================================================
# EXTRACT LANDMARKS
# ==========================================================

def extract_landmarks(image, webcam=False):

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if webcam:
        results = video_hands.process(rgb)
    else:
        results = image_hands.process(rgb)

    if not results.multi_hand_landmarks:
        return None

    hand = results.multi_hand_landmarks[0]

    features = []

    for landmark in hand.landmark:
        features.append(landmark.x)
        features.append(landmark.y)

    return features

# ==========================================================
# DRAW LANDMARKS
# ==========================================================

def draw_landmarks(image, webcam=False):

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if webcam:
        results = video_hands.process(rgb)
    else:
        results = image_hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                image,
                hand,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(
                    color=(0,255,0),
                    thickness=2,
                    circle_radius=2
                ),
                mp_drawing.DrawingSpec(
                    color=(255,0,0),
                    thickness=2
                )
            )

    return image