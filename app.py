import streamlit as st
import cv2
import numpy as np
from fer.fer import FER
from PIL import Image

st.set_page_config(page_title="Emotion Recommender", page_icon="\U0001f3ad", layout="centered")

st.markdown("""
<style>
    .main {background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); color: #fff;}
    .stApp {background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);}
    h1, h2, h3, p, span, li {color: #f0f0f0 !important;}
    .emotion-card {
        background: rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 24px;
        margin: 12px 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.12);
    }
    .emotion-badge {
        display: inline-block;
        padding: 8px 24px;
        border-radius: 30px;
        font-size: 1.4rem;
        font-weight: 700;
        margin: 8px 0;
    }
    .rec-section {margin-top: 8px;}
    .bar-bg {background: rgba(255,255,255,0.1); border-radius: 8px; overflow: hidden; margin: 4px 0;}
    .bar-fill {height: 22px; border-radius: 8px; transition: width 0.4s;}
</style>
""", unsafe_allow_html=True)

EMOTION_CONFIG = {
    "happy": {
        "color": "#FFD93D", "icon": "\U0001f60a",
        "music": ["\U0001f3b5 Happy - Pharrell Williams", "\U0001f3b5 Walking on Sunshine - Katrina", "\U0001f3b5 Don't Stop Me Now - Queen"],
        "activities": ["\U0001f3a8 Try a creative hobby", "\U0001f4f8 Capture the moment", "\U0001f91d Spend time with loved ones"],
        "tip": "You're glowing! Spread the positivity and make someone else smile today.",
    },
    "sad": {
        "color": "#5B9BD5", "icon": "\U0001f622",
        "music": ["\U0001f3b5 Fix You - Coldplay", "\U0001f3b5 Let It Be - The Beatles", "\U0001f3b5 Someone Like You - Adele"],
        "activities": ["\U0001f4d6 Journal your thoughts", "\U0001f6b6 Take a gentle walk", "\u260e Call a friend"],
        "tip": "It's okay to feel sad. Be kind to yourself \u2014 this feeling will pass.",
    },
    "angry": {
        "color": "#E74C3C", "icon": "\U0001f620",
        "music": ["\U0001f3b5 Breathe Me - Sia", "\U0001f3b5 Weightless - Marconi Union", "\U0001f3b5 Calm Down - Rema"],
        "activities": ["\U0001f9d8 Try deep breathing (4-7-8)", "\U0001f3cb Go for a workout", "\U0001f58a Write down what's bothering you"],
        "tip": "Anger is energy. Channel it into something productive.",
    },
    "surprise": {
        "color": "#F39C12", "icon": "\U0001f632",
        "music": ["\U0001f3b5 Bohemian Rhapsody - Queen", "\U0001f3b5 Mr. Brightside - The Killers", "\U0001f3b5 Thunder - Imagine Dragons"],
        "activities": ["\U0001f4dd Reflect on what surprised you", "\U0001f4f1 Share the moment", "\U0001f30d Explore something new"],
        "tip": "Surprises keep life exciting! Stay curious and open.",
    },
    "fear": {
        "color": "#8E44AD", "icon": "\U0001f628",
        "music": ["\U0001f3b5 Brave - Sara Bareilles", "\U0001f3b5 Rise Up - Andra Day", "\U0001f3b5 Fight Song - Rachel Platten"],
        "activities": ["\U0001f9d8 Practice grounding (5-4-3-2-1)", "\U0001f4ac Talk to someone you trust", "\u270d List things you can control"],
        "tip": "Courage isn't the absence of fear \u2014 it's acting in spite of it.",
    },
    "disgust": {
        "color": "#27AE60", "icon": "\U0001f612",
        "music": ["\U0001f3b5 Here Comes the Sun - Beatles", "\U0001f3b5 Three Little Birds - Bob Marley", "\U0001f3b5 Beautiful Day - U2"],
        "activities": ["\U0001f6bf Take a refreshing break", "\U0001f33f Step into nature", "\U0001f37d Eat something you love"],
        "tip": "Redirect your focus to things that bring you comfort.",
    },
    "neutral": {
        "color": "#95A5A6", "icon": "\U0001f610",
        "music": ["\U0001f3b5 Lo-fi Chill Beats", "\U0001f3b5 Clair de Lune - Debussy", "\U0001f3b5 Weightless - Marconi Union"],
        "activities": ["\U0001f4da Read a book", "\u2615 Enjoy a warm drink", "\U0001f3af Set a small goal for today"],
        "tip": "A calm mind is a powerful mind. Use this clarity wisely.",
    },
}


@st.cache_resource
def load_detector():
    return FER(mtcnn=False)


def draw_results(image, detections):
    """Draw bounding boxes and emotion labels on the image."""
    img = image.copy()
    for det in detections:
        x, y, w, h = det["box"]
        emotions = det["emotions"]
        dominant = max(emotions, key=emotions.get)
        conf = emotions[dominant]
        config = EMOTION_CONFIG.get(dominant, EMOTION_CONFIG["neutral"])
        hex_c = config["color"].lstrip("#")
        bgr = tuple(int(hex_c[i : i + 2], 16) for i in (4, 2, 0))
        cv2.rectangle(img, (x, y), (x + w, y + h), bgr, 2)
        label = f"{config['icon']} {dominant} {conf:.0%}"
        cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr, 2)
    return img


st.markdown("# \U0001f3ad Emotion Recommendation System")
st.markdown("*Snap a photo and get personalized recommendations based on your mood.*")
st.divider()

detector = load_detector()

img_data = st.camera_input("Show your face to the camera and click \U0001f4f8")

if img_data is not None:
    image = np.array(Image.open(img_data))
    frame_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    with st.spinner("Analyzing your emotion..."):
        detections = detector.detect_emotions(frame_bgr)

    if not detections:
        st.warning("No face detected. Please try again with better lighting and face the camera directly.")
    else:
        emotions = detections[0]["emotions"]
        dominant = max(emotions, key=emotions.get)
        confidence = emotions[dominant]
        config = EMOTION_CONFIG.get(dominant, EMOTION_CONFIG["neutral"])

        annotated = draw_results(image, detections)
        st.image(annotated, caption="Detected Face", use_column_width=True)

        st.markdown(
            f'<div class="emotion-card"><span class="emotion-badge" '
            f'style="background:{config["color"]}; color:#000;">'
            f'{config["icon"]} {dominant.upper()}</span>'
            f"<p>Confidence: <b>{confidence:.1%}</b></p></div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Emotion Breakdown")
        for emo, score in sorted(emotions.items(), key=lambda x: -x[1]):
            c = EMOTION_CONFIG.get(emo, EMOTION_CONFIG["neutral"])
            pct = int(score * 100)
            st.markdown(
                f'<div class="bar-bg"><div class="bar-fill" '
                f'style="width:{max(pct, 2)}%; background:{c["color"]};">'
                f"&nbsp;{c['icon']} {emo} {pct}%</div></div>",
                unsafe_allow_html=True,
            )

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="emotion-card rec-section">', unsafe_allow_html=True)
            st.markdown("#### \U0001f3b6 Music For You")
            for song in config["music"]:
                st.markdown(f"- {song}")
            st.markdown("</div>", unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="emotion-card rec-section">', unsafe_allow_html=True)
            st.markdown("#### \U0001f4a1 Suggested Activities")
            for act in config["activities"]:
                st.markdown(f"- {act}")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            f'<div class="emotion-card">\U0001f4ac <b>Wellness Tip:</b> {config["tip"]}</div>',
            unsafe_allow_html=True,
        )
else:
    st.info("Click the camera button above to capture your photo.")
    st.markdown(
        """
        ### How it works
        1. **Capture** \u2014 Take a photo using your webcam
        2. **Detect** \u2014 OpenCV + CNN analyzes your facial expression
        3. **Recommend** \u2014 Get music, activities & wellness tips for your mood
        """
    )
