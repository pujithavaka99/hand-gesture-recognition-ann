import streamlit as st
import cv2
import numpy as np
import av
from PIL import Image

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)

from predictor import predict_gesture

from mediapipe_utils import (
    extract_landmarks,
    draw_landmarks,
)

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="Hand Gesture Recognition",
    page_icon="✋",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main{
    padding-top:20px;
}

.block-container{
    padding-top:2rem;
}

.title{
    font-size:40px;
    font-weight:bold;
    color:#1f77b4;
}

.subtitle{
    font-size:18px;
    color:gray;
}

.metric-card{
    background:#f8f9fa;
    padding:15px;
    border-radius:12px;
    border:1px solid #dcdcdc;
}

.footer{
    text-align:center;
    color:gray;
    font-size:14px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# TITLE
# ==========================================================

st.markdown(
    "<div class='title'>✋ Hand Gesture Recognition using ANN</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>MediaPipe Hands + Artificial Neural Network</div>",
    unsafe_allow_html=True
)

st.markdown("---")

# ==========================================================
# GESTURE ICONS
# ==========================================================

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

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("Project")

st.sidebar.success("Artificial Neural Network")

st.sidebar.info("MediaPipe Hands")

st.sidebar.markdown("---")

st.sidebar.write("### Model")

st.sidebar.metric(
    label="Gesture Classes",
    value="19"
)

st.sidebar.markdown("---")

st.sidebar.write("### Supported Gestures")

for gesture in gesture_icons:

    st.sidebar.write(
        gesture_icons[gesture],
        gesture.title()
    )

st.sidebar.markdown("---")

mode = st.sidebar.radio(

    "Select Mode",

    [

        "Upload Image",

        "Live Webcam"

    ]

)

st.subheader(mode)

st.markdown("---")
# ==========================================================
# UPLOAD IMAGE
# ==========================================================

if mode == "Upload Image":

    uploaded = st.file_uploader(

        "Upload a Hand Gesture Image",

        type=[

            "jpg",

            "jpeg",

            "png"

        ]

    )

    if uploaded is not None:

        image = Image.open(uploaded)

        image = np.array(image)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

        # ---------------------------------------
        # Extract Hand Features
        # ---------------------------------------

        features = extract_landmarks(image)

        if features is None:

            st.error("❌ No hand detected.")

        else:

            gesture, confidence = predict_gesture(features)

            output = draw_landmarks(image.copy(),webcam=False)

            rgb = cv2.cvtColor(
                output,
                cv2.COLOR_BGR2RGB
            )

            icon = gesture_icons.get(
                gesture.lower(),
                "✋"
            )

            col1, col2 = st.columns([2,1])

            # =====================================
            # IMAGE
            # =====================================

            with col1:

                st.image(
                    rgb,
                    width=700
                )

            # =====================================
            # PREDICTION
            # =====================================

            with col2:

                st.success("Prediction")

                st.metric(

                    "Gesture",

                    f"{icon} {gesture.title()}"

                )

                st.metric(

                    "Confidence",

                    f"{confidence*100:.2f}%"

                )

                st.progress(
                    float(confidence)
                )

                st.write("### Prediction Status")

                if confidence > 0.90:

                    st.success("Excellent Prediction")

                elif confidence > 0.75:

                    st.success("High Confidence")

                elif confidence > 0.50:

                    st.warning("Medium Confidence")

                else:

                    st.error("Low Confidence")

            st.markdown("---")

            # =====================================
            # SUMMARY
            # =====================================

            c1, c2 = st.columns(2)

            with c1:

                st.info(f"""

### Prediction Summary

**Gesture**

{icon} {gesture.title()}

**Confidence**

{confidence*100:.2f}%

""")

            with c2:

                st.info("""

### Model Information

- Artificial Neural Network

- MediaPipe Hands

- 21 Hand Landmarks

- 42 Features

- 19 Gesture Classes

""")

            with st.expander("View Technical Details"):

                st.write("Classifier : ANN")

                st.write("Landmarks : 21")

                st.write("Input Features : 42")

                st.write("Prediction : Multi-class Classification")

# ==========================================================
# LIVE WEBCAM PROCESSOR
# ==========================================================

class GestureProcessor(VideoProcessorBase):

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        output = image.copy()

        # ---------------------------------------------
        # Draw Hand Landmarks
        # ---------------------------------------------

        output = draw_landmarks(output)

        # ---------------------------------------------
        # Extract Features
        # ---------------------------------------------

        features = extract_landmarks(
            image,
            webcam=True
        )

        if features is not None:

            gesture, confidence = predict_gesture(features)

            icon = gesture_icons.get(
                gesture.lower(),
                "✋"
            )

            # Display Prediction Box
            cv2.rectangle(
                output,
                (10,10),
                (350,100),
                (40,40,40),
                -1
            )

            cv2.putText(
                output,
                f"{icon} {gesture.title()}",
                (20,45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,0),
                2
            )

            cv2.putText(
                output,
                f"Confidence : {confidence*100:.2f}%",
                (20,80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255,255,255),
                2
            )

        else:

            cv2.putText(
                output,
                "Show Your Hand",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,0,255),
                2
            )

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


# ==========================================================
# LIVE WEBCAM MODE
# ==========================================================

if mode == "Live Webcam":

    st.info(
        "Click START below and allow camera permission."
    )

    webrtc_streamer(

        key="hand-gesture-recognition",
        mode=WebRtcMode.SENDRECV,

        video_processor_factory=GestureProcessor,

        media_stream_constraints={
            "video":True,
            "audio":False
        },

        async_processing=True

    )

    st.markdown("---")

    st.markdown("### Supported Gestures")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("👍", "Like")
        st.metric("👎", "Dislike")
        st.metric("✊", "Fist")
        st.metric("✋", "Palm")

    with col2:
        st.metric("✌️", "Peace")
        st.metric("👌", "OK")
        st.metric("🤘", "Rock")
        st.metric("📞", "Call")

    with col3:
        st.metric("1️⃣", "One")
        st.metric("3️⃣", "Three")
        st.metric("4️⃣", "Four")
        st.metric("🙌", "Two Up")

    with col4:
        st.metric("🛑", "Stop")
        st.metric("🔇", "Mute")
        st.metric("✋", "Stop Inverted")
        st.metric("❌", "No Gesture")
# ==========================================================
# ABOUT PROJECT
# ==========================================================

st.markdown("---")

with st.expander("ℹ️ About This Project"):

    st.markdown("""
## ✋ Hand Gesture Recognition using ANN

This application recognizes hand gestures using
**MediaPipe Hands** and an **Artificial Neural Network (ANN)**.

### Workflow

1. Upload Image / Open Webcam
2. Detect Hand using MediaPipe
3. Extract 21 Hand Landmarks
4. Convert to 42 Numerical Features
5. Scale Features
6. Predict Gesture using ANN

---

### Technologies Used

- Python
- Streamlit
- OpenCV
- MediaPipe Hands
- TensorFlow / Keras
- Scikit-Learn
- NumPy

---

### Model Information

- Model : Artificial Neural Network
- Hand Landmarks : 21
- Input Features : 42
- Output Classes : 19
- Prediction Type : Multi-Class Classification

---

### Supported Gestures

👍 Like

👎 Dislike

✊ Fist

✋ Palm

✌️ Peace

👌 OK

🤘 Rock

📞 Call

1️⃣ One

3️⃣ Three

4️⃣ Four

🙌 Two Up

🛑 Stop

🔇 Mute

✋ Stop Inverted

❌ No Gesture

""")

# ==========================================================
# PROJECT STATISTICS
# ==========================================================

st.markdown("---")

st.subheader("📊 Project Statistics")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Classes", "19")

with c2:
    st.metric("Landmarks", "21")

with c3:
    st.metric("Features", "42")

with c4:
    st.metric("Model", "ANN")

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
"""
<div class='footer'>

<b>✋ Hand Gesture Recognition using Artificial Neural Network</b>

<br><br>

Developed using
<b>Python</b> |
<b>Streamlit</b> |
<b>MediaPipe Hands</b> |
<b>TensorFlow</b>

</div>
""",
unsafe_allow_html=True
)