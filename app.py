import streamlit as st
import cv2
import numpy as np
import av
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

from predictor import predict_gesture
from mediapipe_utils import extract_landmarks, draw_landmarks

st.set_page_config(page_title="GestureAI | Hand Gesture Recognition", page_icon="✋", layout="wide")

# ---------- Premium dark dashboard styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#080d18; --panel:#111b2d; --muted:#9aabc4; --blue:#58a6ff; --cyan:#55d6e8; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp {
  background: radial-gradient(circle at 10% 0%,rgba(55,111,190,.18),transparent 28%),
              radial-gradient(circle at 92% 8%,rgba(117,87,205,.15),transparent 26%),var(--bg);
  color:#edf4ff;
}
[data-testid="stHeader"] { background:rgba(8,13,24,.8); }
[data-testid="stSidebar"] { background:#0d1524; border-right:1px solid rgba(148,163,184,.17); }
.block-container { max-width:1450px; padding-top:2rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#edf4ff !important; }
p,label,.stMarkdown,[data-testid="stMetricLabel"] { color:var(--muted); }
.hero {
  padding:30px 34px; border:1px solid rgba(88,166,255,.25); border-radius:22px;
  background:linear-gradient(120deg,rgba(22,45,78,.97),rgba(24,28,57,.96));
  box-shadow:0 18px 55px rgba(0,0,0,.22); margin-bottom:22px; position:relative; overflow:hidden;
}
.hero:after { content:"✋"; position:absolute; right:7%; top:0; font-size:112px; opacity:.10; transform:rotate(-14deg); }
.eyebrow { color:#83ddeb; text-transform:uppercase; letter-spacing:2px; font-size:.72rem; font-weight:700; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:clamp(1.8rem,4vw,2.8rem); line-height:1.12; font-weight:700; color:#f4f8ff; margin:10px 0; }
.hero-sub { color:#b9c9e2; font-size:1rem; max-width:720px; }
.pill { display:inline-block; padding:6px 11px; border-radius:999px; background:rgba(85,214,232,.12); border:1px solid rgba(85,214,232,.25); color:#80e3ef; font-size:.75rem; font-weight:700; }
.panel { background:linear-gradient(145deg,rgba(20,32,52,.96),rgba(15,24,40,.96)); border:1px solid rgba(148,163,184,.17); border-radius:17px; padding:18px 20px; min-height:105px; }
.panel-label { color:#91a5c2; font-size:.76rem; text-transform:uppercase; letter-spacing:1.1px; font-weight:700; }
.panel-value { color:#f4f8ff; font-family:'Space Grotesk',sans-serif; font-size:1.6rem; font-weight:700; margin-top:8px; }
.panel-note { color:#9aabc4; font-size:.8rem; margin-top:3px; }
.section-title { font-family:'Space Grotesk',sans-serif; color:#edf4ff; font-size:1.35rem; font-weight:600; margin:8px 0 3px; }
.section-sub { color:#9aabc4; font-size:.9rem; margin-bottom:15px; }
.gesture-chip { display:inline-block; padding:7px 10px; margin:4px 3px; border-radius:10px; background:#17243a; border:1px solid rgba(148,163,184,.17); color:#d9e7fb; font-size:.82rem; }
div[data-testid="stFileUploader"] { background:rgba(17,26,43,.72); border:1px dashed rgba(88,166,255,.45); border-radius:15px; padding:12px; }
div[data-testid="stMetric"] { background:rgba(22,34,56,.82); border:1px solid rgba(148,163,184,.17); border-radius:13px; padding:13px 15px; }
.stButton>button { border-radius:10px; border:1px solid rgba(88,166,255,.4); background:linear-gradient(100deg,#2878d0,#6258c9); color:white; font-weight:700; min-height:43px; }
[data-testid="stExpander"] { background:rgba(17,26,43,.72); border:1px solid rgba(148,163,184,.17); border-radius:13px; }
.footer { color:#7789a5; text-align:center; font-size:.82rem; padding-top:18px; border-top:1px solid rgba(148,163,184,.17); margin-top:28px; }
</style>
""", unsafe_allow_html=True)

gesture_icons = {
    "call":"📞", "dislike":"👎", "fist":"✊", "four":"4️⃣", "like":"👍",
    "mute":"🔇", "ok":"👌", "one":"1️⃣", "palm":"🖐️", "peace":"✌️",
    "rock":"🤘", "stop":"🛑", "stop_inverted":"✋", "three":"3️⃣",
    "two_up":"🙌", "two_up_inverted":"🙌", "no_gesture":"❌"
}

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## ✋ GestureAI")
    st.caption("Computer vision · Neural networks")
    st.markdown("---")
    st.markdown("### Workspace")
    mode = st.radio("Choose input source", ["Live Webcam", "Upload Image"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("### Model overview")
    st.metric("Gesture classes", "19")
    st.metric("Hand landmarks", "21")
    st.metric("Input features", "42")
    st.markdown("---")
    st.markdown("### Supported gestures")
    for name, icon in gesture_icons.items():
        st.markdown(f"<span class='gesture-chip'>{icon} {name.replace('_',' ').title()}</span>", unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Pipeline")
    st.markdown("Image / Webcam → MediaPipe → 21 landmarks → 42 features → ANN")

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="eyebrow">AI · Computer Vision · Deep Learning</div>
  <div class="hero-title">Hand Gesture Recognition</div>
  <div class="hero-sub">An interactive gesture recognition system powered by MediaPipe Hands and an Artificial Neural Network.</div>
  <div style="margin-top:18px"><span class="pill">● ANN MODEL</span> &nbsp; <span class="pill">● MEDIAPIPE HAND TRACKING</span></div>
</div>
""", unsafe_allow_html=True)

facts = st.columns(4)
for col, title, value, note in [
    (facts[0], "Classifier", "ANN", "Neural network"),
    (facts[1], "Hand points", "21", "MediaPipe landmarks"),
    (facts[2], "Input size", "42", "Numerical features"),
    (facts[3], "Output classes", "19", "Gesture categories"),
]:
    with col:
        st.markdown(f"<div class='panel'><div class='panel-label'>{title}</div><div class='panel-value'>{value}</div><div class='panel-note'>{note}</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------- Upload image mode ----------
if mode == "Upload Image":
    st.markdown("<div class='section-title'>Image analysis</div><div class='section-sub'>Upload a hand gesture image to run it through the recognition pipeline.</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"], help="Use a clear image where the hand is visible.")
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        image_array = np.array(image)
        image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        features = extract_landmarks(image_bgr)

        if features is None:
            st.error("No hand detected. Try another image with a clearly visible hand.")
        else:
            gesture, confidence = predict_gesture(features)
            output = draw_landmarks(image_bgr.copy(), webcam=False)
            output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            icon = gesture_icons.get(gesture.lower(), "✋")
            confidence_pct = float(confidence) * 100

            image_col, result_col = st.columns([1.65, 1], gap="large")
            with image_col:
                st.markdown("#### Processed image")
                st.image(output_rgb, use_container_width=True)
            with result_col:
                st.markdown("#### Recognition result")
                st.markdown(f"<div class='panel'><div class='panel-label'>Detected gesture</div><div class='panel-value'>{icon} {gesture.replace('_',' ').title()}</div><div class='panel-note'>ANN model prediction</div></div>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                st.metric("Prediction confidence", f"{confidence_pct:.2f}%")
                st.progress(max(0.0, min(float(confidence), 1.0)))
                if confidence > 0.90:
                    st.success("Excellent confidence")
                elif confidence > 0.75:
                    st.success("High confidence")
                elif confidence > 0.50:
                    st.warning("Moderate confidence")
                else:
                    st.error("Low confidence")
            with st.expander("View prediction details"):
                left, right = st.columns(2)
                left.write("**Predicted class:** " + str(gesture))
                left.write(f"**Confidence:** {confidence_pct:.2f}%")
                right.write("**Classifier:** Artificial Neural Network")
                right.write("**Feature extractor:** MediaPipe Hands")
                right.write("**Input features:** 42")

# ---------- Webcam processor ----------
class GestureProcessor(VideoProcessorBase):
    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        output = image.copy()
        output = draw_landmarks(output)
        features = extract_landmarks(image, webcam=True)

        if features is not None:
            gesture, confidence = predict_gesture(features)
            icon = gesture_icons.get(gesture.lower(), "✋")
            cv2.rectangle(output, (10, 10), (390, 112), (24, 35, 55), -1)
            cv2.rectangle(output, (10, 10), (390, 112), (88, 166, 255), 2)
            cv2.putText(output, f"{icon} {gesture.replace('_',' ').title()}", (24, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (120, 225, 245), 2)
            cv2.putText(output, f"Confidence: {confidence * 100:.2f}%", (24, 86),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 248, 255), 2)
        else:
            cv2.rectangle(output, (10, 10), (330, 65), (24, 35, 55), -1)
            cv2.putText(output, "Show your hand to the camera", (22, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 225, 245), 2)

        return av.VideoFrame.from_ndarray(output, format="bgr24")

# ---------- Live webcam mode ----------
if mode == "Live Webcam":
    st.markdown("<div class='section-title'>Live gesture detection</div><div class='section-sub'>Start the camera, show one hand clearly, and watch the model identify the gesture.</div>", unsafe_allow_html=True)
    st.info("Select START in the webcam controls and allow camera permission when your browser asks.")
    webrtc_streamer(
        key="hand-gesture-recognition",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["turn:openrelay.metered.ca:80"], "username": "openrelayproject", "credential": "openrelayproject"}
            ]
        },
        video_processor_factory=GestureProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        video_html_attrs={"autoPlay": True, "playsInline": True, "muted": True},
    )
    st.caption("Tip: Keep your hand inside the camera frame with good lighting.")

# ---------- About / workflow ----------
with st.expander("How this AI system works"):
    st.markdown("""
    1. **Input:** The system receives a hand image from an uploaded image or webcam.
    2. **Hand detection:** MediaPipe Hands detects the hand and identifies 21 landmarks.
    3. **Feature extraction:** Landmark coordinates are converted into 42 numerical features.
    4. **Feature scaling:** Extracted features are passed through the saved scaler.
    5. **ANN prediction:** The trained Artificial Neural Network predicts a gesture class.
    6. **Output:** The application displays the predicted gesture and confidence score.
    """)
with st.expander("Technology stack"):
    a, b, c = st.columns(3)
    a.markdown("**Computer vision**"); a.write("OpenCV"); a.write("MediaPipe Hands")
    b.markdown("**Machine learning**"); b.write("TensorFlow / Keras"); b.write("Scikit-learn"); b.write("ANN")
    c.markdown("**Application**"); c.write("Python"); c.write("Streamlit"); c.write("Streamlit-WebRTC")

st.markdown("""
<div class="footer"><strong>GestureAI · Hand Gesture Recognition using ANN</strong><br>
Built with Python · MediaPipe · TensorFlow · Streamlit</div>
""", unsafe_allow_html=True)
