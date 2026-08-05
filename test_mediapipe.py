import cv2

from mediapipe_utils import extract_landmarks, draw_landmarks

# Read Image
image = cv2.imread("images.jpg")

# Extract Landmarks
features = extract_landmarks(image)

if features is None:
    print("No Hand Detected")

else:
    print("Total Features :", len(features))

    print(features[:10])

# Draw Landmarks
image = draw_landmarks(image)

cv2.imshow("Hand", image)

cv2.waitKey(0)

cv2.destroyAllWindows()