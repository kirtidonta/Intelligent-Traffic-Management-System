import streamlit as st
import cv2
from ultralytics import YOLO
import time
import pandas as pd

st.set_page_config(page_title="Smart Traffic System", layout="wide")

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0a192f, #0f2a43, #123b5a);
}

.block-container {
    padding-top: 2rem;
    background: transparent;
}

.card {
    background: rgba(255, 255, 255, 0.92);
    padding: 18px;
    border-radius: 16px;
    margin: 10px 0;
    text-align:center;
    box-shadow: 0px 8px 20px rgba(0,0,0,0.25);
}

.big {
    font-size:20px;
    font-weight:700;
    color:#111827;
    margin-bottom:8px;
}

.alert {
    background:#ef4444;
    padding:12px;
    border-radius:12px;
    color:white;
    font-weight:bold;
    text-align:center;
}

.good {
    background:#22c55e;
    padding:12px;
    border-radius:12px;
    color:white;
    text-align:center;
}

div.stButton {
    display: flex;
    justify-content: center;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------- TITLE ----------
st.markdown(
    "<h1 style='text-align:center; color:white;'>🚦 Smart Traffic Control Centre</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; color:#cbd5e1; font-size:16px;'>Real-time traffic management system </p>",
    unsafe_allow_html=True
)

# ---------- START BUTTON ----------
col1, col2, col3 = st.columns([1,2,1])
with col2:
    start = st.button("🚀 Start System")

# ---------- MODEL ----------
model = YOLO("yolov8n.pt", task="detect")

# ---------- LAYOUT ----------
col1, col2 = st.columns(2)

frame1 = col1.empty()
frame2 = col2.empty()

info1 = col1.empty()
info2 = col2.empty()

alert1_box = col1.empty()
alert2_box = col2.empty()

chart1_title = col1.empty()
chart1_box = col1.empty()

chart2_title = col2.empty()
chart2_box = col2.empty()

signal1 = 30
signal2 = 30

# ---------- VIDEO INPUTS AND RUN SYSTEM ----------
if start:
    cap1 = cv2.VideoCapture(r"C:\Users\kirti\My Projects\traffic-system\videos\traffic.mp4")
    cap2 = cv2.VideoCapture(r"C:\Users\kirti\My Projects\traffic-system\videos\traffic1.mp4")

    history1 = []
    history2 = []

    while cap1.isOpened() and cap2.isOpened():
        ret1, f1 = cap1.read()
        ret2, f2 = cap2.read()

        if not ret1 or not ret2:
            break

        f1 = cv2.resize(f1, (500, 300))
        f2 = cv2.resize(f2, (500, 300))

        def process(frame):
            results = model(frame)
            counts = {"car":0,"bike":0,"bus":0,"truck":0}

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    if cls == 2: counts["car"] += 1
                    elif cls == 3: counts["bike"] += 1
                    elif cls == 5: counts["bus"] += 1
                    elif cls == 7: counts["truck"] += 1

            return sum(counts.values()), counts

        total1, c1 = process(f1)
        total2, c2 = process(f2)

        if total1 > 40:
            signal1 = min(signal1 + 5, 90)
        else:
            signal1 = max(signal1 - 3, 20)

        if total2 > 40:
            signal2 = min(signal2 + 5, 90)
        else:
            signal2 = max(signal2 - 3, 20)

        alert1 = "🚨 Possible Traffic Incident" if total1 < 5 else "✅ Normal Traffic Flow"
        alert2 = "🚨 Possible Traffic Incident" if total2 < 5 else "✅ Normal Traffic Flow"

        history1.append(total1)
        history2.append(total2)

        if len(history1) > 20:
            history1.pop(0)
        if len(history2) > 20:
            history2.pop(0)

        df1 = pd.DataFrame(history1, columns=["Vehicle Count"])
        df2 = pd.DataFrame(history2, columns=["Vehicle Count"])

        # -------- INTERSECTION 1 ----------
        info1.markdown(f"""
        <div class='card'>
        <div class='big'>📍 Intersection 1</div>
        🚗 Vehicles: <b>{total1}</b><br>
        🚦 Signal: <b>{signal1} sec</b><br>
        🚗 Cars {c1['car']} | 🏍 Bikes {c1['bike']}<br>
        🚌 Buses {c1['bus']} | 🚛 Trucks {c1['truck']}
        </div>
        """, unsafe_allow_html=True)

        # -------- INTERSECTION 2 ----------
        info2.markdown(f"""
        <div class='card'>
        <div class='big'>📍 Intersection 2</div>
        🚗 Vehicles: <b>{total2}</b><br>
        🚦 Signal: <b>{signal2} sec</b><br>
        🚗 Cars {c2['car']} | 🏍 Bikes {c2['bike']}<br>
        🚌 Buses {c2['bus']} | 🚛 Trucks {c2['truck']}
        </div>
        """, unsafe_allow_html=True)

        # -------- ALERTS ----------
        alert1_box.markdown(
            f"<div class='alert' if '🚨' in alert1 else 'good'>{alert1}</div>",
            unsafe_allow_html=True
        )

        alert2_box.markdown(
            f"<div class='alert' if '🚨' in alert2 else 'good'>{alert2}</div>",
            unsafe_allow_html=True
        )
         

        

        # -------- GRAPHS ----------
        chart1_title.markdown(
            "<h3 style='color:white;'>📊 Intersection 1 Traffic Trend</h3>",
            unsafe_allow_html=True
        )
        chart1_box.line_chart(df1)

        chart2_title.markdown(
            "<h3 style='color:white;'>📊 Intersection 2 Traffic Trend</h3>",
            unsafe_allow_html=True
        )
        chart2_box.line_chart(df2)

        frame1.image(cv2.cvtColor(f1, cv2.COLOR_BGR2RGB))
        frame2.image(cv2.cvtColor(f2, cv2.COLOR_BGR2RGB))

        time.sleep(0.03)

    cap1.release()
    cap2.release()