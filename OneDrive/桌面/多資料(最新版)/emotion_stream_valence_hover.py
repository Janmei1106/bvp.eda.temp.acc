# -*- coding: utf-8 -*-
# Emotion Stream — Hover 狀態提示（QHC + Arousal/Valence）
# 逐點播放 + 粉紅 QHC 主線 + 四項虛線 + KPI
# 游標移到 QHC 線上會顯示「情緒狀態」與 Arousal/Valence 數值
#
# 執行：streamlit run emotion_stream_valence_hover.py

from __future__ import annotations
import os, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Emotion Stream — Hover 狀態提示", layout="wide")

# ---------------------- 資料讀取 ----------------------
def try_load_local() -> pd.DataFrame | None:
    for name in ["combined_data.csv.xlsx", "combined_data.xlsx", "combined_data.csv"]:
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
df_raw.columns = [str(c).strip() for c in df_raw.columns]

# 欄位對應：BVP / EDA / TEMP；ACC 以 X/Y/Z 合成（若有）
def build_dataframe(df_in: pd.DataFrame) -> pd.DataFrame:
    cols = {c.upper(): c for c in df_in.columns}
    def pick(*names):
        for n in names:
            u = n.upper()
            if u in cols: 
                return pd.to_numeric(df_in[cols[u]], errors="coerce")
        return pd.Series([np.nan]*len(df_in))
    # time
    if "SEC" in cols: t = pd.to_numeric(df_in[cols["SEC"]], errors="coerce")
    elif "TIME" in cols: t = pd.to_numeric(df_in[cols["TIME"]], errors="coerce")
    else: t = pd.Series(np.arange(len(df_in)), name="sec")
    bvp  = pick("BVP")
    eda  = pick("EDA")
    temp = pick("TEMP","TEMPERATURE")
    ax = pick("ACC X","ACCX","AX")
    ay = pick("ACC Y","ACCY","AY")
    az = pick("ACC Z","ACCZ","AZ")
    if ax.notna().any() and ay.notna().any() and az.notna().any():
        acc = np.sqrt(np.square(ax.fillna(0))+np.square(ay.fillna(0))+np.square(az.fillna(0)))
    else:
        acc = pick("ACC","ACC MAG","ACC_MAG","ACCELERATION")
    out = pd.DataFrame({"sec":t, "BVP":bvp, "EDA":eda, "TEMP":temp, "ACC":acc})
    for c in out.columns: out[c] = pd.to_numeric(out[c], errors="coerce").ffill().bfill()
    return out

df = build_dataframe(df_raw)

# ---------------------- 指標與曲線 ----------------------
def minmax(x: pd.Series) -> np.ndarray:
    x = pd.to_numeric(x, errors="coerce").to_numpy()
    lo = np.nanmin(x); hi = np.nanmax(x); rng = hi - lo
    if not np.isfinite(lo) or not np.isfinite(hi) or rng < 1e-9:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (rng + 1e-9)

def smooth(x, window=15):
    if window <= 1: return x.astype(float)
    if len(x) < window: return x.astype(float)
    k = np.ones(window)/window
    return np.convolve(x, k, mode="same")

def compute_scores(df: pd.DataFrame):
    bvp_n  = minmax(df["BVP"]); eda_n  = minmax(df["EDA"])
    temp_n = minmax(df["TEMP"]); acc_n  = minmax(df["ACC"])
    # Arousal（0~1）
    ar = 0.45*bvp_n + 0.30*eda_n + 0.20*acc_n + 0.05*(1.0 - temp_n)
    ar = np.clip(ar, 0.0, 1.0)
    # Valence（-1~1，正向為正）
    va = 0.40*temp_n - 0.30*eda_n - 0.30*acc_n
    vmax = np.nanmax(np.abs(va)) or 1.0
    va = np.clip(va / vmax, -1.0, 1.0)
    # QHC（資料驅動 + 平滑）
    qhc = smooth((0.45*bvp_n + 0.3*eda_n + 0.2*acc_n + 0.05*(1-temp_n))*100, window=21)
    return ar, va, qhc, bvp_n, eda_n, temp_n, acc_n

arousal, valence, qhc, bvp_n, eda_n, temp_n, acc_n = compute_scores(df)
df["Arousal"] = arousal; df["Valence"] = valence; df["QHC"] = qhc

# 情緒標籤（依 Arousal / Valence）
def label_from_av(ar, va):
    if ar > 0.6 and va >= 0.2: return "正向高喚醒（興奮/熱情）"
    if ar > 0.6 and va <  0.2: return "負向高喚醒（緊張/壓力）"
    if ar <= 0.4 and va >= 0.2: return "正向低喚醒（放鬆/滿足）"
    if ar <= 0.4 and va <  0.2: return "負向低喚醒（疲倦/低落）"
    return "中性/專注"

labels = np.array([label_from_av(a, v) for a, v in zip(arousal, valence)], dtype=object)

# ---------------------- UI 控制 ----------------------
c = st.columns(6)
speed   = c[0].slider("播放速度（步/秒）", 0.5, 15.0, 4.0, 0.5)
window  = c[1].slider("主圖視窗（點數）", 50, 2500, 400, 50)
loop    = c[2].toggle("循環播放", True)
show_refs = c[3].toggle("疊加四項虛線", True)
show_all  = c[4].toggle("總覽模式", False)
hover_more= c[5].toggle("tooltip 顯示四項原值", False)

PINK = "rgba(233,30,99,1.0)"
BLUE = "rgba(33,150,243,.9)"
ORAN = "rgba(255,152,0,.9)"
GREEN= "rgba(76,175,80,.9)"
GRAY = "rgba(158,158,158,.9)"

def dashed_trace(x, y, name, color):
    return go.Scatter(x=x, y=y, name=name,
                      line=dict(color=color, dash="dash", width=2),
                      hovertemplate=f"{name}: "+"%{y:.2f}<extra></extra>")

# ---------------------- 逐點播放 ----------------------
if "i" not in st.session_state: st.session_state.i = 0
i = int(st.session_state.i)

KPI = st.empty()
CHART = st.empty()

while True:
    left = max(0, i - int(window))
    sub = df.iloc[left:i+1].copy()
    if len(sub) < 2:
        i += 1
        if i >= len(df): i = 0 if loop else len(df)-1
        continue

    # KPI 卡
    bvp_now = float(sub["BVP"].iloc[-1]); eda_now = float(sub["EDA"].iloc[-1])
    temp_now= float(sub["TEMP"].iloc[-1]); acc_now= float(sub["ACC"].iloc[-1])
    ar_now  = float(sub["Arousal"].iloc[-1]); va_now = float(sub["Valence"].iloc[-1])
    KPI.markdown(f"""
    <div style="display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:4px 0 8px">
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff"><div style="font-size:12px;color:#7a8798">BVP</div><div style="font-weight:700;font-size:22px">{bvp_now:.2f}</div></div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff"><div style="font-size:12px;color:#7a8798">EDA</div><div style="font-weight:700;font-size:22px">{eda_now:.2f} <span style="font-size:12px;color:#9aa">μS</span></div></div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff"><div style="font-size:12px;color:#7a8798">TEMP</div><div style="font-weight:700;font-size:22px">{temp_now:.2f} <span style="font-size:12px;color:#9aa">°C</span></div></div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff"><div style="font-size:12px;color:#7a8798">ACC |m|</div><div style="font-weight:700;font-size:22px">{acc_now:.2f}</div></div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff"><div style="font-size:12px;color:#7a8798">Arousal</div><div style="font-weight:700;font-size:22px">{ar_now:.2f}</div></div>
      <div style="padding:12px 16px;border-radius:12px;border:1px solid #eee;background:#fff"><div style="font-size:12px;color:#7a8798">Valence</div><div style="font-weight:700;font-size:22px">{va_now:+.2f}</div></div>
    </div>
    """, unsafe_allow_html=True)

    # 主圖（含 hover 狀態）
    t = sub["sec"].to_numpy()
    # 準備 customdata：Arousal, Valence, BVP, EDA, TEMP, ACC, label
    idx = slice(left, i+1)
    cd = np.column_stack([
        arousal[idx], valence[idx],
        df["BVP"].to_numpy()[idx], df["EDA"].to_numpy()[idx], df["TEMP"].to_numpy()[idx], df["ACC"].to_numpy()[idx],
        labels[idx]
    ])

    # hovertemplate：顯示狀態 + AV，必要時顯示四項原值
    if hover_more:
        htmp = (
            "時間: %{x:.1f}s<br>"
            "QHC: %{y:.1f}<br>"
            "狀態: %{customdata[6]}<br>"
            "Arousal: %{customdata[0]:.2f} | Valence: %{customdata[1]:+.2f}<br>"
            "BVP: %{customdata[2]:.2f} | EDA: %{customdata[3]:.2f} μS<br>"
            "TEMP: %{customdata[4]:.2f} °C | ACC: %{customdata[5]:.2f}<extra></extra>"
        )
    else:
        htmp = (
            "時間: %{x:.1f}s<br>"
            "QHC: %{y:.1f}<br>"
            "狀態: %{customdata[6]}<br>"
            "Arousal: %{customdata[0]:.2f} | Valence: %{customdata[1]:+.2f}<extra></extra>"
        )

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.65,0.35])
    # 四項虛線
    if show_refs:
        fig.add_trace(go.Scatter(x=t, y=minmax(sub["BVP"]),  name="BVP (norm)",  line=dict(color=BLUE,  dash="dash", width=2),
                                 hovertemplate="BVP (norm): %{y:.2f}<extra></extra>"), 1,1)
        fig.add_trace(go.Scatter(x=t, y=minmax(sub["EDA"]),  name="EDA (norm)",  line=dict(color=ORAN,  dash="dash", width=2),
                                 hovertemplate="EDA (norm): %{y:.2f}<extra></extra>"), 1,1)
        fig.add_trace(go.Scatter(x=t, y=minmax(sub["TEMP"]), name="TEMP (norm)", line=dict(color=GREEN, dash="dash", width=2),
                                 hovertemplate="TEMP (norm): %{y:.2f}<extra></extra>"), 1,1)
        fig.add_trace(go.Scatter(x=t, y=minmax(sub["ACC"]),  name="ACC (norm)",  line=dict(color=GRAY,  dash="dash", width=2),
                                 hovertemplate="ACC (norm): %{y:.2f}<extra></extra>"), 1,1)

    # QHC 主線（加上 customdata + hovertemplate）
    fig.add_trace(go.Scatter(
        x=t, y=sub["QHC"], name="QHC",
        line=dict(color=PINK, width=3),
        fill="tozeroy", fillcolor="rgba(233,30,99,0.10)",
        customdata=cd, hovertemplate=htmp
    ), 1,1)

    # Arousal / Valence 副圖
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

    CHART.plotly_chart(fig, use_container_width=True, theme="streamlit")

    # 前進
    i += 1
    if i >= len(df): i = 0 if loop else len(df)-1
    st.session_state.i = i
    time.sleep(max(0.03, 0.10/float(speed)))
