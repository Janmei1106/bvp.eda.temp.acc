# -*- coding: utf-8 -*-
from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Emotion Stream Plot", layout="wide", initial_sidebar_state="expanded")
st.title("QHC 逐點播放（粉紅主線 + 四項虛線）")

def try_load_local() -> pd.DataFrame | None:
    candidates = ["combined_data.csv.xlsx", "combined_data.xlsx", "combined_data.csv"]
    for name in candidates:
        p = os.path.join(os.getcwd(), name)
        if os.path.exists(p):
            try:
                if name.endswith(".csv"):
                    return pd.read_csv(p, encoding="utf-8-sig")
                else:
                    return pd.read_excel(p, engine="openpyxl")
            except Exception:
                continue
    return None

def load_data() -> pd.DataFrame:
    df = try_load_local()
    if df is None:
        st.warning("找不到資料檔，請上傳（支援 .csv / .xlsx）")
        up = st.file_uploader("上傳資料檔", type=["csv","xlsx"])
        if up is None:
            st.stop()
        if up.name.endswith(".csv"):
            df = pd.read_csv(up, encoding="utf-8-sig")
        else:
            df = pd.read_excel(up, engine="openpyxl")
    return df

df = load_data()
df.columns = [str(c).strip().lower() for c in df.columns]
df = df.rename(columns={"heartrate":"hr","bvp":"hr","temperature":"temp","acceleration":"acc","acc_mag":"acc","timestamp":"sec","time":"sec"})
if "sec" not in df.columns:
    df.insert(0, "sec", np.arange(len(df)))
need = ["sec","hr","eda","temp","acc"]
keep = [c for c in need if c in df.columns]
df = df[keep].copy()
for c in keep:
    df[c] = pd.to_numeric(df[c], errors="coerce")
if "hr" not in df.columns: df["hr"] = np.nan
for c in ["hr","eda","temp","acc"]:
    df[c] = df[c].ffill().bfill()

def minmax(x):
    x = pd.to_numeric(x, errors="coerce")
    lo = np.nanmin(x); hi = np.nanmax(x); rng = hi - lo
    if not np.isfinite(lo) or not np.isfinite(hi) or rng < 1e-9:
        return np.zeros(len(x))
    return (x - lo) / (rng + 1e-9)

def compute_score_and_qhc(df):
    hr   = minmax(df["hr"])
    eda  = minmax(df["eda"])
    temp = 1.0 - minmax(df["temp"])
    acc  = minmax(df["acc"])
    score = (0.45*hr + 0.30*eda + 0.20*acc + 0.05*temp)
    score = np.clip(score, 0, 1)
    base  = np.sin(np.linspace(0, 10*np.pi, len(score)))
    qhc   = (0.3 + 0.7*score) * base * 100.0
    return score, qhc

df["score"], df["qhc"] = compute_score_and_qhc(df)

c = st.columns(5)
speed  = c[0].slider("播放速度（步/秒）", 0.5, 12.0, 3.0, 0.5)
window = c[1].slider("顯示視窗（點數）", 50, 2500, 300, 50)
loop   = c[2].toggle("循環播放", True)
show_refs = c[3].toggle("疊加四項虛線", True)
show_all  = c[4].toggle("總覽模式", False)

PINK = "rgba(233,30,99,1.0)"
def dashed_trace(x, y, name, color):
    return go.Scatter(x=x, y=y, name=name, line=dict(color=color, dash="dash", width=2),
                      hovertemplate=f"{name}: "+"%{y:.2f}<extra></extra>")

if show_all:
    t = df["sec"].to_numpy()
    fig = go.Figure()
    if show_refs:
        fig.add_trace(dashed_trace(t, minmax(df["hr"]),   "HR (norm)",   "rgba(33,150,243,.85)"))
        fig.add_trace(dashed_trace(t, minmax(df["eda"]),  "EDA (norm)",  "rgba(255,152,0,.85)"))
        fig.add_trace(dashed_trace(t, minmax(df["temp"]), "TEMP (norm)", "rgba(76,175,80,.85)"))
        fig.add_trace(dashed_trace(t, minmax(df["acc"]),  "ACC (norm)",  "rgba(158,158,158,.9)"))
    fig.add_trace(go.Scatter(x=t, y=df["qhc"], name="QHC", line=dict(color=PINK, width=3),
                             fill="tozeroy", fillcolor="rgba(233,30,99,0.10)",
                             hovertemplate="QHC: %{y:.1f}<extra></extra>"))
    fig.update_layout(template="simple_white", height=520, margin=dict(l=10,r=10,t=10,b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                      xaxis=dict(title=None, gridcolor="rgba(0,0,0,.05)"),
                      yaxis=dict(title="Normalized；QHC 原尺度", gridcolor="rgba(0,0,0,.06)"),
                      hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")
    st.stop()

if "i" not in st.session_state:
    st.session_state.i = 0

i = int(st.session_state.i)
KPI = st.empty()
CHART = st.empty()

while True:
    left = max(0, i - int(window))
    sub = df.iloc[left:i+1].copy()
    if len(sub) < 2:
        i += 1
        if i >= len(df):
            i = 0 if loop else len(df)-1
        continue

    hr_now   = float(sub["hr"].iloc[-1]) if "hr" in sub else np.nan
    eda_now  = float(sub["eda"].iloc[-1]) if "eda" in sub else np.nan
    temp_now = float(sub["temp"].iloc[-1]) if "temp" in sub else np.nan
    acc_now  = float(sub["acc"].iloc[-1]) if "acc" in sub else np.nan
    score_now= float(sub["score"].iloc[-1])
    KPI.markdown(f"""
    <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:4px 0 8px">
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff">
        <div style="font-size:12px;color:#7a8798">HR</div>
        <div style="font-weight:700;font-size:22px">{hr_now:.0f} <span style="font-size:12px;color:#9aa">bpm</span></div>
      </div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff">
        <div style="font-size:12px;color:#7a8798">EDA</div>
        <div style="font-weight:700;font-size:22px">{eda_now:.2f} <span style="font-size:12px;color:#9aa">μS</span></div>
      </div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff">
        <div style="font-size:12px;color:#7a8798">TEMP</div>
        <div style="font-weight:700;font-size:22px">{temp_now:.2f} <span style="font-size:12px;color:#9aa">°C</span></div>
      </div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff">
        <div style="font-size:12px;color:#7a8798">ACC</div>
        <div style="font-weight:700;font-size:22px">{acc_now:.2f}</div>
      </div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff">
        <div style="font-size:12px;color:#7a8798">Score</div>
        <div style="font-weight:700;font-size:22px">{score_now:.2f}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    t = sub["sec"].to_numpy()
    fig = go.Figure()
    if show_refs:
        fig.add_trace(dashed_trace(t, minmax(sub["hr"]),   "HR (norm)",   "rgba(33,150,243,.9)"))
        fig.add_trace(dashed_trace(t, minmax(sub["eda"]),  "EDA (norm)",  "rgba(255,152,0,.9)"))
        fig.add_trace(dashed_trace(t, minmax(sub["temp"]), "TEMP (norm)", "rgba(76,175,80,.9)"))
        fig.add_trace(dashed_trace(t, minmax(sub["acc"]),  "ACC (norm)",  "rgba(158,158,158,.9)"))
    fig.add_trace(go.Scatter(x=t, y=sub["qhc"], name="QHC",
                             line=dict(color=PINK, width=3), fill="tozeroy",
                             fillcolor="rgba(233,30,99,0.10)",
                             hovertemplate="QHC: %{y:.1f}<extra></extra>"))
    fig.update_layout(template="simple_white", height=520, margin=dict(l=10,r=10,t=10,b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                      xaxis=dict(title=None, gridcolor="rgba(0,0,0,.05)"),
                      yaxis=dict(title="Normalized；QHC 原尺度", gridcolor="rgba(0,0,0,.06)"),
                      hovermode="x unified")
    CHART.plotly_chart(fig, use_container_width=True, theme="streamlit")

    i += 1
    if i >= len(df):
        i = 0 if loop else len(df)-1
    st.session_state.i = i
    time.sleep(max(0.03, 0.10/float(speed)))