# Emotion-Based Recommendation System

Real-time facial emotion detection with personalized recommendations powered by OpenCV + Deep Learning + Streamlit.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## Features

- **Webcam capture** via Streamlit camera input
- **Face detection** using OpenCV Haar Cascades
- **Emotion classification** (7 emotions) via pre-trained CNN
- **Personalized recommendations**: music, activities, and wellness tips
- **Emotion breakdown chart** showing confidence scores

## Tech Stack

| Component | Library |
|-----------|---------|
| UI | Streamlit |
| Face Detection | OpenCV |
| Emotion Model | FER (CNN on FER2013) |
| Image Processing | Pillow, NumPy |

## Supported Emotions

Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral
