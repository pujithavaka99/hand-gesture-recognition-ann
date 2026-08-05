import cv2
import av
import streamlit as st

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from mediapipe_utils import extract_landmarks
from predictor import predict_gesture


st.set_page_config(
    page_title="Live Hand Gesture Recognition",
    page_icon="📷",
    layout="wide"
)

st.title("📷 Live Hand Gesture Recognition")

st.write(
    "Show your hand gesture to the webcam. "
    "The ANN model will predict the gesture in real time."
)


gesture_icons = {
    "call":"📞",
    "dislike":"👎",
    "fist":"✊",
    "four":"4️⃣",
    "like":"👍",
    "mute":"🔇",
    "ok":"👌",
    "one":"1️⃣",
    "palm":"🖐️",
    "peace":"✌️",
    "rock":"🤘",
    "stop":"🛑",
    "stop_inverted":"✋",
    "three":"3️⃣",
    "two_up":"🙌",
    "two_up_inverted":"🙌",
    "no_gesture":"❌"
}


class GestureProcessor(VideoProcessorBase):

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        features = extract_landmarks(image)

        if features is not None:

            gesture, confidence = predict_gesture(features)

            icon = gesture_icons.get(
                gesture.lower(),
                "✋"
            )

            cv2.putText(
                image,
                f"{icon} {gesture}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

            cv2.putText(
                image,
                f"{confidence*100:.2f}%",
                (20,80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,255,0),
                2
            )

        else:

            cv2.putText(
                image,
                "No Hand Detected",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


webrtc_streamer(
    key="gesture",
    video_processor_factory=GestureProcessor,
    media_stream_constraints={
        "video":True,
        "audio":False
    }
)