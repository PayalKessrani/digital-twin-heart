import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os, gdown, zipfile

# ── Dataset Load ──
@st.cache_data
def load_data():
    if not os.path.exists("ptbxl_database.csv"):
        gdown.download(
            "https://drive.google.com/uc?id=16rSYX_i1mHiDN9CIpUjGEH3vj5W-TKH5",
            "dataset.zip", quiet=True
        )
        with zipfile.ZipFile("dataset.zip", "r") as z:
            z.extractall("dataset")
    path = "dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/"
    return pd.read_csv(path + "ptbxl_database.csv")

df = load_data()

# ── Page Setup ──
st.set_page_config(
    page_title="Digital Twin Heart",
    page_icon="🫀",
    layout="wide"
)

st.title("🫀 Digital Twin — Cardiovascular System")
st.markdown("**Enter patient parameters to get automatic diagnosis**")
st.divider()

# ── Sidebar Inputs ──
st.sidebar.header("Patient Parameters")
age = st.sidebar.slider("Age (years)",        1,   100,  45)
hr  = st.sidebar.slider("Heart Rate (BPM)",  30,   200,  72)
sbp = st.sidebar.slider("Systolic BP",        70,  220, 120)
dbp = st.sidebar.slider("Diastolic BP",       40,  140,  80)
wt  = st.sidebar.slider("Weight (kg)",        30,  150,  70)

analyze = st.sidebar.button("Analyze Patient", type="primary")

if analyze:

    # ── Condition Logic ──
    if hr < 60:
        cond, color, ecg_amp = "Bradycardia", "#2255cc", 0.35
        msg = "Low Heart Rate Detected"
    elif hr > 100:
        cond, color, ecg_amp = "Tachycardia", "#cc2222", 0.65
        msg = "High Heart Rate Detected"
    elif sbp > 140 or dbp > 90:
        cond, color, ecg_amp = "Hypertension", "#cc7700", 0.85
        msg = "High Blood Pressure Detected"
    else:
        cond, color, ecg_amp = "Normal", "#00cc55", 1.0
        msg = "Normal Cardiac Function"

    bmi     = round(wt / ((170/100)**2), 1)
    co      = round(hr * 70 / 1000, 2)
    map_val = round(dbp + (sbp-dbp)/3)
    pp      = sbp - dbp
    similar = len(df[df['age'].between(age-5, age+5)])

    risk = 0
    if hr < 60 or hr > 100: risk += 30
    if sbp > 140 or dbp > 90: risk += 35
    if age > 60: risk += 10
    if bmi > 30: risk += 15

    if risk == 0:
        status = "Healthy ✅"
    elif risk <= 30:
        status = "Mild Abnormal ⚠️"
    elif risk <= 60:
        status = "Abnormal ⚠️"
    else:
        status = "Critical 🚨"

    # ── Status Banner ──
    if cond == "Normal":
        st.success(f"**{status} — {msg}**")
    elif risk > 60:
        st.error(f"**{status} — {msg}**")
    else:
        st.warning(f"**{status} — {msg}**")

    # ── Metrics ──
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cardiac Output",   f"{co} L/min")
    c2.metric("MAP",              f"{map_val} mmHg")
    c3.metric("Pulse Pressure",   f"{pp} mmHg")
    c4.metric("Similar Patients", f"{similar}")

    st.divider()

    # ── Plots ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor('#0d0d1a')
    for ax in axes.flat:
        ax.set_facecolor('#16213e')
    fig.suptitle(
        f"Digital Twin | {cond} | {status}",
        fontsize=13, fontweight='bold', color='white'
    )

    # Heart shape
    ax1 = axes[0, 0]
    t  = np.linspace(0, 2*np.pi, 100)
    hx = 16*np.sin(t)**3
    hy = 13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t)
    ax1.fill(hx, hy, color=color, alpha=0.85)
    ax1.plot(hx, hy, 'w-', linewidth=1.5)
    ax1.text(0, 3,  f"{hr}",   ha='center', fontsize=24,
             fontweight='bold', color='white')
    ax1.text(0, -4, "BPM",     ha='center', fontsize=13, color='white')
    ax1.text(0, -9, cond,      ha='center', fontsize=9,
             color='white', style='italic')
    ax1.set_xlim(-20,20); ax1.set_ylim(-20,15)
    ax1.set_aspect('equal'); ax1.axis('off')
    ax1.set_title("Digital Heart Model",
                   fontsize=11, fontweight='bold', color='white')

    # ECG signal
    ax2 = axes[0, 1]
    samples = 1000
    period  = max(30, int(100*60/hr))
    ecg     = np.zeros(samples)
    for s in range(0, samples, period):
        px=[0,5,10,15,20,22,24,26,28,38,48,period]
        py=[0,-0.05,0,0.1,0,-0.3,
            0.8*ecg_amp,-0.15,0,0.15,0,0]
        for i in range(len(px)-1):
            x0,x1=px[i],px[i+1]
            y0,y1=py[i],py[i+1]
            for k in range(x1-x0):
                idx=s+x0+k
                if 0<=idx<samples:
                    ecg[idx]=y0+(y1-y0)*k/max(x1-x0,1)
    ax2.plot(ecg, color=color, linewidth=1.2)
    ax2.set_title(f"ECG Signal — {cond}",
                   fontsize=11, fontweight='bold', color='white')
    ax2.set_xlabel("Samples (10 sec)", color='#aaa')
    ax2.set_ylabel("Amplitude (mV)", color='#aaa')
    ax2.tick_params(colors='#aaa')
    ax2.axhline(y=0, color='#444', linewidth=0.8)
    ax2.grid(True, alpha=0.2)

    # Parameter bars
    ax3 = axes[1, 0]
    pn = ['Heart Rate\n(60-100)', 'Systolic\n(90-130)',
          'Diastolic\n(60-85)', 'Weight\n(50-90)']
    pv = [hr, sbp, dbp, wt]
    pr = [(60,100),(90,130),(60,85),(50,90)]
    pc = ['#00cc55' if pr[i][0]<=pv[i]<=pr[i][1]
          else '#cc2222' for i in range(4)]
    bars = ax3.bar(pn, pv, color=pc, edgecolor='#333')
    for bar, val in zip(bars, pv):
        ax3.text(bar.get_x()+bar.get_width()/2,
                 bar.get_height()+1, str(val),
                 ha='center', fontsize=10,
                 fontweight='bold', color='white')
    ax3.set_title("Parameter Health Status",
                   fontsize=11, fontweight='bold', color='white')
    ax3.tick_params(colors='#aaa')
    ax3.grid(axis='y', alpha=0.2)

    # Report
    ax4 = axes[1, 1]
    ax4.axis('off')
    ax4.text(0.02, 0.97, "Patient Report",
             fontsize=12, fontweight='bold',
             color='white', transform=ax4.transAxes)
    items = [
        ("Age",            f"{age} years"),
        ("Heart Rate",     f"{hr} BPM"),
        ("Systolic BP",    f"{sbp} mmHg"),
        ("Diastolic BP",   f"{dbp} mmHg"),
        ("Weight",         f"{wt} kg"),
        ("BMI",            f"{bmi}"),
        ("Cardiac Output", f"{co} L/min"),
        ("Condition",      cond),
        ("Status",         status),
        ("PTB-XL Similar", f"{similar} patients"),
    ]
    yp = 0.88
    for lbl, val in items:
        cl = '#00cc55' if 'Healthy' in val else \
             '#cc2222' if 'Critical' in val else \
             '#ffaa00' if 'Abnormal' in val else '#ccc'
        ax4.text(0.02, yp, f"{lbl}:", fontsize=9,
                 fontweight='bold', color='#aaa',
                 transform=ax4.transAxes)
        ax4.text(0.50, yp, val, fontsize=9,
                 color=cl, transform=ax4.transAxes)
        yp -= 0.085

    plt.tight_layout()
    st.pyplot(fig)

    # ── Recommendations ──
    st.divider()
    st.subheader("Recommendations")
    if cond == "Normal":
        st.info("All parameters are normal. Maintain healthy lifestyle.")
        st.info("Checkup every 6 months recommended.")
    elif cond == "Bradycardia":
        st.warning("Consult cardiologist for slow heart rate.")
        st.warning("Monitor heart rate daily.")
    elif cond == "Tachycardia":
        st.warning("Avoid caffeine and stress.")
        st.warning("Rest and consult doctor immediately.")
    elif cond == "Hypertension":
        st.warning("Reduce salt intake immediately.")
        st.warning("Monitor blood pressure daily.")

else:
    st.info("Set parameters in sidebar and click Analyze Patient")
