import streamlit as st
import pickle
import joblib
import numpy as np
import pandas as pd

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Genre Predictor",
    page_icon="🎵",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0a0a0f;
    color: #e8e6f0;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── App container ── */
.block-container {
    max-width: 780px;
    padding: 2.5rem 2rem 4rem;
}

/* ── Hero title ── */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.05;
    background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 60%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3rem;
}
.hero-sub {
    font-size: 0.95rem;
    color: #6b7280;
    margin-bottom: 2.5rem;
    font-weight: 300;
    letter-spacing: 0.02em;
}

/* ── Card ── */
.card {
    background: #111118;
    border: 1px solid #1f1f2e;
    border-radius: 18px;
    padding: 2rem 2rem 1.5rem;
    margin-bottom: 1.5rem;
}

/* ── Section label ── */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 1.2rem;
}

/* ── Slider labels ── */
.slider-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.2rem;
}
.slider-name {
    font-size: 0.9rem;
    font-weight: 500;
    color: #c9c4d8;
}
.slider-unit {
    font-size: 0.75rem;
    color: #4b5563;
}

/* ── Streamlit slider overrides ── */
div[data-testid="stSlider"] > div > div > div > div {
    background: #a78bfa !important;
}
div[data-testid="stSlider"] > div > div > div {
    background: #1f1f2e !important;
}

/* ── Predict button ── */
div[data-testid="stButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #7c3aed 0%, #2563eb 100%);
    color: #fff;
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    border: none;
    border-radius: 12px;
    padding: 0.85rem 1.5rem;
    cursor: pointer;
    transition: opacity 0.2s;
    margin-top: 0.5rem;
}
div[data-testid="stButton"] > button:hover { opacity: 0.88; }

/* ── Result badge ── */
.genre-badge {
    display: inline-block;
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0.3rem 0 0.1rem;
}
.confidence-tag {
    display: inline-block;
    font-size: 0.8rem;
    font-weight: 500;
    color: #34d399;
    background: #052e16;
    border-radius: 999px;
    padding: 0.25rem 0.8rem;
    margin-left: 0.6rem;
    vertical-align: middle;
    position: relative;
    top: -0.4rem;
}

/* ── Probability bars ── */
.prob-row {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 0.6rem;
}
.prob-genre {
    width: 110px;
    font-size: 0.82rem;
    color: #9ca3af;
    text-align: right;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    flex-shrink: 0;
}
.prob-track {
    flex: 1;
    height: 6px;
    background: #1f1f2e;
    border-radius: 999px;
    overflow: hidden;
}
.prob-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.6s cubic-bezier(.16,1,.3,1);
}
.prob-pct {
    width: 38px;
    font-size: 0.78rem;
    color: #6b7280;
    text-align: right;
    flex-shrink: 0;
}
.top-genre .prob-genre { color: #e8e6f0; font-weight: 600; }
.top-genre .prob-pct   { color: #a78bfa; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        # Try joblib first (for sklearn models)
        return joblib.load("genre_knn.pkl")
    except Exception as e:
        # Fallback to pickle if joblib fails
        try:
            with open("genre_knn.pkl", "rb") as f:
                return pickle.load(f, encoding='latin1')
        except Exception:
            with open("genre_knn.pkl", "rb") as f:
                return pickle.load(f, encoding='bytes')

try:
    model = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Genre Predictor</div>', unsafe_allow_html=True)
st.markdown("<div class=\"hero-sub\">Drop in your track's audio features and discover its genre.</div>", unsafe_allow_html=True)

if not model_loaded:
    st.error("⚠️  `genre_knn.pkl` not found. Place it in the same folder as this script.")
    st.stop()


# ── Input card ────────────────────────────────────────────────────────────────
st.markdown('<div class="card"><div class="section-label">Audio Features</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="slider-row"><span class="slider-name">Tempo</span><span class="slider-unit">BPM</span></div>', unsafe_allow_html=True)
    tempo = st.slider("Tempo (BPM)", min_value=40, max_value=220, value=120, step=1, label_visibility="collapsed")

    st.markdown('<div class="slider-row"><span class="slider-name">Energy</span><span class="slider-unit">0 – 1</span></div>', unsafe_allow_html=True)
    energy = st.slider("Energy", min_value=0.0, max_value=1.0, value=0.6, step=0.01, label_visibility="collapsed")

with col2:
    st.markdown('<div class="slider-row"><span class="slider-name">Danceability</span><span class="slider-unit">0 – 1</span></div>', unsafe_allow_html=True)
    danceability = st.slider("Danceability", min_value=0.0, max_value=1.0, value=0.7, step=0.01, label_visibility="collapsed")

    st.markdown('<div class="slider-row"><span class="slider-name">Acousticness</span><span class="slider-unit">0 – 1</span></div>', unsafe_allow_html=True)
    acousticness = st.slider("Acousticness", min_value=0.0, max_value=1.0, value=0.2, step=0.01, label_visibility="collapsed")

st.markdown('</div>', unsafe_allow_html=True)  # close card


# ── Predict ───────────────────────────────────────────────────────────────────
predict_btn = st.button("✦  Predict Genre")

if predict_btn:
    features = np.array([[tempo, energy, danceability, acousticness]])
    prediction = model.predict(features)[0]

    # Probabilities (works for classifiers that support predict_proba)
    try:
        proba = model.predict_proba(features)[0]
        classes = model.classes_
        prob_df = (
            pd.DataFrame({"genre": classes, "prob": proba})
            .sort_values("prob", ascending=False)
            .reset_index(drop=True)
        )
        top_conf = prob_df.iloc[0]["prob"]
        has_proba = True
    except AttributeError:
        has_proba = False
        top_conf = None

    # ── Result card ──
    conf_html = f'<span class="confidence-tag">{top_conf:.0%} confidence</span>' if has_proba else ""
    st.markdown(f"""
    <div class="card">
        <div class="section-label">Predicted Genre</div>
        <div>
            <span class="genre-badge">{prediction}</span>
            {conf_html}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Probability breakdown ──
    if has_proba:
        # Gradient palette cycling through purple → blue → teal
        palette = [
            "#a78bfa", "#818cf8", "#60a5fa", "#38bdf8",
            "#34d399", "#6ee7b7", "#93c5fd", "#c4b5fd",
        ]

        bars_html = '<div class="card"><div class="section-label">Probability Breakdown</div>'
        for i, row in prob_df.iterrows():
            pct = row["prob"] * 100
            color = palette[i % len(palette)]
            top_cls = "top-genre" if i == 0 else ""
            bars_html += f"""
            <div class="prob-row {top_cls}">
                <div class="prob-genre">{row['genre']}</div>
                <div class="prob-track">
                    <div class="prob-fill" style="width:{pct:.1f}%; background:{color};"></div>
                </div>
                <div class="prob-pct">{pct:.1f}%</div>
            </div>"""
        bars_html += "</div>"
        st.markdown(bars_html, unsafe_allow_html=True)

    # ── Feature summary ──
    st.markdown(f"""
    <div class="card">
        <div class="section-label">Input Summary</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.6rem 2rem;">
            <div style="color:#6b7280; font-size:0.83rem;">Tempo</div>
            <div style="font-size:0.88rem;">{tempo} BPM</div>
            <div style="color:#6b7280; font-size:0.83rem;">Energy</div>
            <div style="font-size:0.88rem;">{energy:.2f}</div>
            <div style="color:#6b7280; font-size:0.83rem;">Danceability</div>
            <div style="font-size:0.88rem;">{danceability:.2f}</div>
            <div style="color:#6b7280; font-size:0.83rem;">Acousticness</div>
            <div style="font-size:0.88rem;">{acousticness:.2f}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)