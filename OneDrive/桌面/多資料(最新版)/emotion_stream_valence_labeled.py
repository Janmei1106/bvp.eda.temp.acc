# -*- coding: utf-8 -*-
# Emotion Stream (Arousal + Valence) — 逐點播放 + AV 平面 + QHC
# ---------------------------------------------------------------
# 放在和資料檔同一資料夾，直接執行：
#   streamlit run emotion_stream_valence.py
#
# 檔名自動偵測（依序）：
#   combined_data.csv.xlsx → combined_data.xlsx → combined_data.csv
#
# 需求：streamlit plotly pandas numpy openpyxl

from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Emotion Stream — Arousal & Valence", layout="wide")

# ---------------------- 資料讀取 ----------------------
def try_load_local() -> pd.DataFrame | None:
    cands = ["combined_data.csv.xlsx", "combined_data.xlsx", "combined_data.csv"]
    for name in cands:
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

def load_df() -> pd.DataFrame:
    df = try_load_local()
    if df is None:
        st.warning("找不到資料檔，請上傳（.csv / .xlsx）")
        up = st.file_uploader("上傳資料檔", type=["csv","xlsx"])
        if up is None: st.stop()
        if up.name.endswith(".csv"):
            df = pd.read_csv(up, encoding="utf-8-sig")
        else:
            df = pd.read_excel(up, engine="openpyxl")
    return df

df_raw = load_df()
# 標頭清洗
df_raw.columns = [str(c).strip() for c in df_raw.columns]

# 欄位對應：直接使用 BVP / EDA / TEMP；ACC 由 X/Y/Z 合成（若已存在 ACC 也接受）
def build_dataframe(df_in: pd.DataFrame) -> pd.DataFrame:
    cols = {c.upper(): c for c in df_in.columns}
    # 時間/索引
    if "SEC" in cols:
        t = pd.to_numeric(df_in[cols["SEC"]], errors="coerce")
    elif "TIME" in cols:
        t = pd.to_numeric(df_in[cols["TIME"]], errors="coerce")
    else:
        t = pd.Series(np.arange(len(df_in)), name="sec")
    # BVP / EDA / TEMP
    def pick(*names):
        for n in names:
            k = n.upper()
            if k in cols: return pd.to_numeric(df_in[cols[k]], errors="coerce")
        return pd.Series([np.nan]*len(df_in))
    bvp  = pick("BVP")
    eda  = pick("EDA")
    temp = pick("TEMP","TEMPERATURE")
    # ACC：優先合成 X/Y/Z；否則找 ACC / ACC MAG
    ax = pick("ACC X","ACCX","AX")
    ay = pick("ACC Y","ACCY","AY")
    az = pick("ACC Z","ACCZ","AZ")
    if ax.notna().any() and ay.notna().any() and az.notna().any():
        acc = np.sqrt(np.square(ax.fillna(0))+np.square(ay.fillna(0))+np.square(az.fillna(0)))
    else:
        acc = pick("ACC","ACC MAG","ACC_MAG","ACCELERATION")
    out = pd.DataFrame({"sec":t, "BVP":bvp, "EDA":eda, "TEMP":temp, "ACC":acc})
    # 補缺值
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce").ffill().bfill()
    return out

df = build_dataframe(df_raw)

# ---------------------- 規範化與指標 ----------------------
def minmax(x: pd.Series) -> np.ndarray:
    x = pd.to_numeric(x, errors="coerce").to_numpy()
    lo = np.nanmin(x); hi = np.nanmax(x); rng = hi - lo
    if not np.isfinite(lo) or not np.isfinite(hi) or rng < 1e-9:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (rng + 1e-9)

def compute_scores(df: pd.DataFrame):
    # min-max to [0,1]
    bvp_n  = minmax(df["BVP"])
    eda_n  = minmax(df["EDA"])
    temp_n = minmax(df["TEMP"])
    acc_n  = minmax(df["ACC"])
    # Arousal：喚醒（越高越緊張/興奮）
    #   0.45*BVP + 0.30*EDA + 0.20*ACC + 0.05*(1 - TEMP)
    ar = 0.45*bvp_n + 0.30*eda_n + 0.20*acc_n + 0.05*(1.0 - temp_n)
    ar = np.clip(ar, 0.0, 1.0)
    # Valence：正負情緒（越高越正向/開心）
    #   0.40*TEMP  - 0.30*EDA  - 0.30*ACC
    va = 0.40*temp_n - 0.30*eda_n - 0.30*acc_n
    # 正規到 [-1,1] 區間（非必要，但視覺友善）
    vmax = np.nanmax(np.abs(va)) or 1.0
    va = np.clip(va / vmax, -1.0, 1.0)
    # QHC：由 arousal 控制振幅的情緒曲線
    base = np.sin(np.linspace(0, 10*np.pi, len(ar)))
    
# 放在 compute_scores 之前（例如第 100 行左右）
def smooth(x, window=15):
    """簡單移動平均平滑"""
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")


# -------- 在 compute_scores 函式內 --------
def compute_scores(df: pd.DataFrame):
    # min-max to [0,1]
    bvp_n  = minmax(df["BVP"])
    eda_n  = minmax(df["EDA"])
    temp_n = minmax(df["TEMP"])
    acc_n  = minmax(df["ACC"])

    ar = 0.45*bvp_n + 0.30*eda_n + 0.20*acc_n + 0.05*(1.0 - temp_n)
    ar = np.clip(ar, 0.0, 1.0)

    va = 0.40*temp_n - 0.30*eda_n - 0.30*acc_n
    vmax = np.nanmax(np.abs(va)) or 1.0
    va = np.clip(va / vmax, -1.0, 1.0)

    # ✅ 改成用 smooth() 直接平滑
    qhc = smooth((0.45*bvp_n + 0.3*eda_n + 0.2*acc_n + 0.05*(1-temp_n)) * 100)

    return ar, va, qhc, bvp_n, eda_n, temp_n, acc_n


arousal, valence, qhc, bvp_n, eda_n, temp_n, acc_n = compute_scores(df)
df["Arousal"] = arousal
df["Valence"] = valence
df["QHC"]     = qhc

# ---------------------- 控制列 ----------------------
c = st.columns(6)
speed   = c[0].slider("播放速度（步/秒）", 0.5, 100.0, 4.0, 0.5)
window  = c[1].slider("主圖視窗（點數）", 50, 2500, 400, 50)
loop    = c[2].toggle("循環播放", True)
show_refs = c[3].toggle("疊加四項虛線", True)
show_plane= c[4].toggle("顯示 AV 平面", True)
show_all  = c[5].toggle("總覽模式", False)

PINK = "rgba(233,30,99,1.0)"
BLUE = "rgba(33,150,243,.9)"
ORAN = "rgba(255,152,0,.9)"
GREEN= "rgba(76,175,80,.9)"
GRAY = "rgba(158,158,158,.9)"

def dashed_trace(x, y, name, color):
    return go.Scatter(x=x, y=y, name=name,
                      line=dict(color=color, dash="dash", width=2),
                      hovertemplate=f"{name}: "+"%{y:.2f}<extra></extra>")

# ---------------------- 總覽模式 ----------------------
if show_all:
    t = df["sec"].to_numpy()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.6, 0.4])
    # Row 1: QHC
    if show_refs:
        fig.add_trace(dashed_trace(t, bvp_n,  "BVP (norm)",  BLUE), 1,1)
        fig.add_trace(dashed_trace(t, eda_n,  "EDA (norm)",  ORAN), 1,1)
        fig.add_trace(dashed_trace(t, temp_n, "TEMP (norm)", GREEN),1,1)
        fig.add_trace(dashed_trace(t, acc_n,  "ACC (norm)",  GRAY), 1,1)
    fig.add_trace(go.Scatter(x=t, y=qhc, name="QHC",
                             line=dict(color=PINK, width=3),
                             fill="tozeroy", fillcolor="rgba(233,30,99,0.10)",
                             hovertemplate="QHC: %{y:.1f}<extra></extra>"), 1,1)
    # Row 2: Arousal & Valence
    fig.add_trace(go.Scatter(x=t, y=arousal, name="Arousal",
                             line=dict(color="rgba(52,152,219,1.0)", width=2),
                             hovertemplate="Arousal: %{y:.2f}<extra></extra>"), 2,1)
    fig.add_trace(go.Scatter(x=t, y=valence, name="Valence",
                             line=dict(color="rgba(46,204,113,1.0)", width=2),
                             hovertemplate="Valence: %{y:.2f}<extra></extra>"), 2,1)

    fig.update_layout(template="simple_white", height=720, margin=dict(l=10,r=10,t=10,b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                      hovermode="x unified")
    fig.update_yaxes(title_text="QHC", row=1, col=1, gridcolor="rgba(0,0,0,.06)")
    fig.update_yaxes(title_text="Arousal / Valence", row=2, col=1, gridcolor="rgba(0,0,0,.06)")
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")
    st.stop()

# ---------------------- 逐點播放 ----------------------
if "i" not in st.session_state:
    st.session_state.i = 0
i = int(st.session_state.i)

KPI  = st.empty()
CH1  = st.empty()
CH2  = st.empty() if show_plane else None

while True:
    left = max(0, i - int(window))
    sub = df.iloc[left:i+1].copy()
    if len(sub) < 2:
        i += 1
        if i >= len(df): i = 0 if loop else len(df)-1
        continue

    # ---------- KPI（當下數值卡） ----------
    bvp_now   = float(sub["BVP"].iloc[-1])
    eda_now   = float(sub["EDA"].iloc[-1])
    temp_now  = float(sub["TEMP"].iloc[-1])
    acc_now   = float(sub["ACC"].iloc[-1])
    ar_now    = float(sub["Arousal"].iloc[-1])
    va_now    = float(sub["Valence"].iloc[-1])
    KPI.markdown(f"""
    <div style="display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:4px 0 8px">
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff">
        <div style="font-size:12px;color:#7a8798">BVP</div>
        <div style="font-weight:700;font-size:22px">{bvp_now:.2f}</div>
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
        <div style="font-size:12px;color:#7a8798">ACC |m|</div>
        <div style="font-weight:700;font-size:22px">{acc_now:.2f}</div>
      </div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff">
        <div style="font-size:12px;color:#7a8798">Arousal</div>
        <div style="font-weight:700;font-size:22px">{ar_now:.2f}</div>
      </div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff">
        <div style="font-size:12px;color:#7a8798">Valence</div>
        <div style="font-weight:700;font-size:22px">{va_now:+.2f}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------- 主圖：QHC + 參考虛線 ----------
    t = sub["sec"].to_numpy()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.65, 0.35])
    # Row 1: QHC
    if show_refs:
        fig.add_trace(dashed_trace(t, minmax(sub["BVP"]),  "BVP (norm)",  BLUE), 1,1)
        fig.add_trace(dashed_trace(t, minmax(sub["EDA"]),  "EDA (norm)",  ORAN), 1,1)
        fig.add_trace(dashed_trace(t, minmax(sub["TEMP"]), "TEMP (norm)", GREEN),1,1)
        fig.add_trace(dashed_trace(t, minmax(sub["ACC"]),  "ACC (norm)",  GRAY), 1,1)
    fig.add_trace(go.Scatter(x=t, y=sub["QHC"], name="QHC",
                             line=dict(color=PINK, width=3),
                             fill="tozeroy", fillcolor="rgba(233,30,99,0.10)",
                             hovertemplate="QHC: %{y:.1f}<extra></extra>"), 1,1)
    # Row 2: Arousal/Valence
    fig.add_trace(go.Scatter(x=t, y=sub["Arousal"], name="Arousal",
                             line=dict(color="rgba(52,152,219,1.0)", width=2),
                             hovertemplate="Arousal: %{y:.2f}<extra></extra>"), 2,1)
    fig.add_trace(go.Scatter(x=t, y=sub["Valence"], name="Valence",
                             line=dict(color="rgba(46,204,113,1.0)", width=2),
                             hovertemplate="Valence: %{y:.2f}<extra></extra>"), 2,1)
    fig.update_layout(template="simple_white", height=720, margin=dict(l=10,r=10,t=10,b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                      hovermode="x unified")
    fig.update_yaxes(title_text="QHC & (BVP/EDA/TEMP/ACC)", row=1, col=1, gridcolor="rgba(0,0,0,.06)")
    fig.update_yaxes(title_text="Arousal / Valence", row=2, col=1, gridcolor="rgba(0,0,0,.06)")
    CH1.plotly_chart(fig, use_container_width=True, theme="streamlit")

    # ---------- AV 平面（可選） ----------
    if show_plane and CH2 is not None:
        # 背景四象限
        plane = go.Figure()
        # 四個矩形：高喚醒/正、負；低喚醒/正、負
        plane.add_shape(type="rect", x0=0.5, x1=1.0, y0=0.0, y1=1.0, fillcolor="rgba(46,204,113,.18)", line=dict(width=0))
        plane.add_shape(type="rect", x0=0.0, x1=0.5, y0=0.0, y1=1.0, fillcolor="rgba(52,152,219,.18)", line=dict(width=0))
        plane.add_shape(type="rect", x0=0.5, x1=1.0, y0=-1.0, y1=0.0, fillcolor="rgba(241,196,15,.18)", line=dict(width=0))
        plane.add_shape(type="rect", x0=0.0, x1=0.5, y0=-1.0, y1=0.0, fillcolor="rgba(231,76,60,.18)", line=dict(width=0))

        # 區域情緒標籤（讓使用者更直觀）
        plane.add_annotation(x=0.75, y=0.7,
                             text="高喚醒\n正向情緒\n(興奮 / 開心)",
                             showarrow=False,
                             font=dict(size=12, color="rgba(0,0,0,.75)"))
        plane.add_annotation(x=0.25, y=0.7,
                             text="低喚醒\n正向情緒\n(放鬆 / 安心)",
                             showarrow=False,
                             font=dict(size=12, color="rgba(0,0,0,.75)"))
        plane.add_annotation(x=0.75, y=-0.7,
                             text="高喚醒\n負向情緒\n(緊張 / 生氣)",
                             showarrow=False,
                             font=dict(size=12, color="rgba(0,0,0,.75)"))
        plane.add_annotation(x=0.25, y=-0.7,
                             text="低喚醒\n負向情緒\n(沮喪 / 無力)",
                             showarrow=False,
                             font=dict(size=12, color="rgba(0,0,0,.75)"))

        # 走勢尾巴
        tail = 200
        x_ar = df["Arousal"].values[max(0, i-tail):i+1]
        y_va = df["Valence"].values[max(0, i-tail):i+1]
        plane.add_trace(go.Scatter(x=x_ar, y=y_va, mode="lines",
                                   line=dict(color="rgba(127,140,141,.6)", width=2),
                                   name="Path", hoverinfo="skip"))
        # 現在位置
        plane.add_trace(go.Scatter(x=[ar_now], y=[va_now], mode="markers",
                                   marker=dict(color=PINK, size=12, line=dict(color="white", width=1.5)),
                                   name="Now", hovertemplate="Arousal: %{x:.2f}<br>Valence: %{y:+.2f}<extra></extra>"))
        plane.update_layout(template="simple_white", height=320, margin=dict(l=10,r=10,t=10,b=10))
        plane.update_xaxes(title_text="Arousal (0–1)", range=[0,1], gridcolor="rgba(0,0,0,.06)")
        plane.update_yaxes(title_text="Valence (−1–1)", range=[-1,1], gridcolor="rgba(0,0,0,.06)")
        CH2.plotly_chart(plane, use_container_width=True, theme="streamlit")

    # ---------- 前進 ----------
    i += 1
    if i >= len(df): i = 0 if loop else len(df)-1
    st.session_state.i = i
    time.sleep(max(0.03, 0.10/float(speed)))
