import streamlit as st
import matplotlib.pyplot as plt
from fastdtw import fastdtw
from io_utils import parse_sets_from_file
from distance import haversine

st.set_page_config(layout="wide")
st.title("Trajectory Outlier Removal Evaluation")

# -----------------------------
# Fixed config (no UI control)
# -----------------------------
DTW_THRESHOLD_KM = 1.0

# -----------------------------
# Helpers
# -----------------------------
def load_file(path):
    with open(path, "r") as f:
        return parse_sets_from_file(f)[0]  # one set per file


# -----------------------------
# Load BUILT-IN datasets (always visible)
# -----------------------------
real_sets = [
    load_file("data/1.txt"),
    load_file("data/2.txt"),
    load_file("data/3.txt"),
]

noise_sets = [
    load_file("data/noise1.txt"),
    load_file("data/noise2.txt"),
    load_file("data/noise3.txt"),
]

# -----------------------------
# UI Controls
# -----------------------------
uploaded = st.file_uploader(
    "Upload CLEANED trajectories (after outlier removal)",
    type=["txt"]
)

cleaned_sets = None
if uploaded:
    cleaned_sets = parse_sets_from_file(uploaded)

# -----------------------------
# Visualization (ALWAYS rendered)
# -----------------------------
st.divider()
st.subheader("Trajectory Visualization")

cols = st.columns(3)

TP = FP = FN = TN = 0  # trajectory-level metrics

for i in range(3):
    with cols[i]:
        st.markdown(f"### Set {i+1}")
        fig, ax = plt.subplots(figsize=(6, 6))

        R = real_sets[i]    # ground truth real
        N = noise_sets[i]   # known noise

        # ---- Plot NOISE (grey, faint) FIRST so REAL sits on top
        for t in N:
            if len(t) < 2:
                continue
            x, y = zip(*t)
            mark_every = max(1, len(t) // 25)
            ax.plot(
                x, y,
                color="0.7",          # grey
                alpha=0.7,
                linewidth=1,
                marker="o",
                markersize=2,
                markevery=mark_every
            )

        # ---- Plot REAL (bold black)
        for t in R:
            if len(t) < 2:
                continue
            x, y = zip(*t)
            mark_every = max(1, len(t) // 25)
            ax.plot(
                x, y,
                color="black",
                alpha=1.0,
                linewidth=2,
                marker="o",
                markersize=3,
                markevery=mark_every
            )

        # ---- Plot CLEANED (if uploaded) - dashed black
        if cleaned_sets:
            C = cleaned_sets[i]

            for t in C:
                if len(t) < 2:
                    continue
                x, y = zip(*t)
                mark_every = max(1, len(t) // 25)
                ax.plot(
                    x, y,
                    color="black",
                    linestyle="--",
                    alpha=0.9,
                    linewidth=2,
                    marker="o",
                    markersize=2,
                    markevery=mark_every
                )

            # ---- Evaluation logic (trajectory-level)
            matched_real = set()
            matched_noise = set()

            for c in C:
                found_match = False

                # Check against REAL
                for ri, r in enumerate(R):
                    d, _ = fastdtw(c, r, dist=haversine)
                    if d < DTW_THRESHOLD_KM:
                        TP += 1
                        matched_real.add(ri)
                        found_match = True
                        break

                # Otherwise check NOISE
                if not found_match:
                    for ni, n in enumerate(N):
                        d, _ = fastdtw(c, n, dist=haversine)
                        if d < DTW_THRESHOLD_KM:
                            FP += 1
                            matched_noise.add(ni)
                            break

            FN += len(R) - len(matched_real)
            TN += len(N) - len(matched_noise)

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(True)

        # Clean look like your example (no legend)
        st.pyplot(fig)

# -----------------------------
# Metrics & Calculations (ALWAYS shown after upload)
# -----------------------------
if cleaned_sets:
    st.divider()
    st.subheader("Evaluation Metrics (Trajectory-Level)")

    precision = TP / (TP + FP) if (TP + FP) > 0 else 1.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 1.0
    f1        = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 1.0
    )

    st.markdown("### Confusion Matrix")
    st.table({
        "Predicted REAL": {
            "Actual REAL": TP,
            "Actual NOISE": FP
        },
        "Predicted OUTLIER": {
            "Actual REAL": FN,
            "Actual NOISE": TN
        }
    })

    st.markdown("### Metric Calculations")
    st.markdown(f"""
**DTW Threshold (fixed)** = {DTW_THRESHOLD_KM:.2f} km  

**True Positives (TP)** = {TP}  
**False Positives (FP)** = {FP}  
**False Negatives (FN)** = {FN}  
**True Negatives (TN)** = {TN}  

---

### Precision  
\\[
\\text{{Precision}} = \\frac{{TP}}{{TP + FP}} =
\\frac{{{TP}}}{{{TP} + {FP}}} = {precision:.4f}
\\]

---

### Recall  
\\[
\\text{{Recall}} = \\frac{{TP}}{{TP + FN}} =
\\frac{{{TP}}}{{{TP} + {FN}}} = {recall:.4f}
\\]

---

### F1-score  
\\[
F1 = \\frac{{2 \\cdot Precision \\cdot Recall}}{{Precision + Recall}}
= {f1:.4f}
\\]
""")

    c1, c2, c3 = st.columns(3)
    c1.metric("Precision", f"{precision:.4f}")
    c2.metric("Recall", f"{recall:.4f}")
    c3.metric("F1-score", f"{f1:.4f}")
