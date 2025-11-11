# -*- coding: utf-8 -*-
# Elegant UI for Emotion Visualization (Streamlit)
# Run:
#   streamlit run emotion_viz_ui.py
#
# Place this file with: combined_data.csv.xlsx

import os
from typing import Iterator, Tuple, Dict
import numpy as np
import pandas as pd
from openpyxl import load_workbook
import streamlit as st
import matplotlib.pyplot as plt

# ----------------------- App Config -----------------------
st.set_page_config(page_title="QHC • 情緒分析儀表板", layout="wide", initial_sidebar_state="expanded")

FS = 64
DATA_FILENAME = "combined_data.csv.xlsx"
LABELS_ORDER = ["緊張", "興奮/激動", "專注/平穩", "放鬆", "疲勞/低喚醒"]

# ----------------------- Global Styles -----------------------
st.markdown("""
<style>
/* Base */
:root {
  --bg: #0b1020;
  --panel: #11162b;
  --ink: #e4e8f7;
  --muted: #9aa3b2;
  --brand: #e91e63;   /* QHC pink */
  --ok: #2ecc71;
  --warn: #f39c12;
  --info: #3498db;
  --dim: rgba(255,255,255,.06);
}
html, body, [class^="css"]  {
  font-family: "Inter", "Noto Sans TC", "PingFang TC", "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
  color: var(--ink);
}
/* Background */
.stApp {
  background: radial-gradient(1200px 600px at 70% -10%, #1a2140 0%, #0b1020 60%);
}
/* Header */
.qhc-header {
  padding: 8px 16px;
  border-radius: 18px;
  background: linear-gradient(90deg, rgba(233,30,99,.15), rgba(52,152,219,.12));
  border: 1px solid var(--dim);
  box-shadow: 0 10px 30px rgba(0,0,0,.35) inset, 0 6px 24px rgba(233,30,99,.10);
}
.qhc-title {font-size: 26px; font-weight:700; letter-spacing: .5px;}
.qhc-sub   {font-size: 13px; color: var(--muted)}
/* Cards */
.card {
  padding: 16px 18px; border-radius: 16px;
  background: var(--panel); border: 1px solid var(--dim);
  box-shadow: 0 10px 30px rgba(0,0,0,.25);
}
.kpi {font-size: 28px; font-weight: 700; letter-spacing: .5px;}
.kpi-label {font-size: 12px; color: var(--muted); margin-top: 2px;}
.badge {
  display:inline-block; padding: 4px 10px; border-radius:999px;
  background: rgba(255,255,255,.06); border:1px solid var(--dim); font-size:12px; margin-right:8px;
}
hr {border: none; height: 1px; background: var(--dim);}
/* Sidebar */
.css-1d391kg, .css-1d391kg h2, .css-1d391kg p { color: var(--ink) !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="qhc-header">
  <div class="qhc-title">💗 QHC 情緒分析儀表板</div>
  <div class="qhc-sub">更優雅的視覺層次、乾淨線條、可調參數。資料僅供展示，非醫療用途。</div>
</div>
""", unsafe_allow_html=True)

# ----------------------- Data Loading -----------------------
def iter_xlsx_rows(path: str) -> Iterator[Tuple[float,float,float,float,float,float]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    header = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    need = ["BVP","EDA","TEMP","ACC X","ACC Y","ACC Z"]
    idx = {h:i for i,h in enumerate(header)}
    if not all(h in idx for h in need):
        st.error(f"XLSX 欄位需包含：{need}，目前是：{header}")
        st.stop()
    for row in ws.iter_rows(min_row=2, values_only=True):
        vals = [row[idx[h]] for h in need]
        if any(v is None for v in vals): continue
        yield tuple(float(v) for v in vals)

@st.cache_data(show_spinner=True)
def load_data(full_path: str) -> pd.DataFrame:
    bvp, eda, temp, ax, ay, az = [], [], [], [], [], []
    for BVP, EDA, TEMP, X, Y, Z in iter_xlsx_rows(full_path):
        bvp.append(BVP); eda.append(EDA); temp.append(TEMP)
        ax.append(X); ay.append(Y); az.append(Z)
    n = len(bvp)
    t = np.arange(n, dtype=float) / FS
    accm = np.sqrt(np.square(ax) + np.square(ay) + np.square(az))
    return pd.DataFrame({"t": t, "BVP": bvp, "EDA": eda, "TEMP": temp, "ACC|m|": accm})

def baseline_stats(x: np.ndarray, base_n: int) -> tuple[float,float]:
    base = x[:max(1, min(len(x), base_n))]
    mu = float(np.mean(base)); sd = float(np.std(base));  sd = 1.0 if sd <= 1e-9 else sd
    return mu, sd

def label_rules(zE, zA, zB, zT, stress, arousal, calm) -> str:
    if stress > 1.2: return "緊張"
    elif arousal > 1.0 and zA > 0.5: return "興奮/激動"
    elif calm > 0.8 and zA < -0.3 and zE < 0.0: return "放鬆"
    elif (zB < -0.6 and zT < -0.3) or (calm > 0.3 and zB < -0.3): return "疲勞/低喚醒"
    else: return "專注/平穩"

@st.cache_data(show_spinner=True)
def compute_windows(df: pd.DataFrame, win_sec: int, step_sec: int) -> pd.DataFrame:
    fs = FS; win = win_sec * fs; step = step_sec * fs; n = df.shape[0]
    if n < win: return pd.DataFrame(columns=["t0","t1","label","stress","arousal","calm","EDA","ACC_std","BVP","TEMP"])
    x_bvp = df["BVP"].to_numpy(); x_eda = df["EDA"].to_numpy(); x_temp= df["TEMP"].to_numpy(); x_acc = df["ACC|m|"].to_numpy()
    base_n = min(n, 60*fs)
    mu_eda, sd_eda = baseline_stats(x_eda, base_n)
    mu_bvp, sd_bvp = baseline_stats(x_bvp, base_n)
    mu_temp, sd_temp = baseline_stats(x_temp, base_n)
    acc_sd_base = float(np.std(x_acc[:base_n] if base_n>1 else x_acc))
    rows = []
    for start in range(0, n - win + 1, step):
        end = start + win
        eda_mean = float(np.mean(x_eda[start:end]))
        acc_std  = float(np.std(x_acc[start:end]))
        bvp_mean = float(np.mean(x_bvp[start:end]))
        temp_mean= float(np.mean(x_temp[start:end]))
        zE = (eda_mean - mu_eda) / sd_eda
        zA = (acc_std - acc_sd_base) / (acc_sd_base if acc_sd_base>1e-9 else 1.0)
        zB = (bvp_mean - mu_bvp) / sd_bvp
        zT = (temp_mean - mu_temp) / sd_temp
        stress = 1.0*zE + 0.6*zB + 0.5*zA - 0.3*zT
        arousal= 0.7*zA + 0.6*zB + 0.6*zE
        calm   = -0.8*zA - 0.6*zE + 0.2*zT
        label = label_rules(zE,zA,zB,zT,stress,arousal,calm)
        rows.append({"t0": start/fs, "t1": end/fs, "label": label, "stress": stress, "arousal": arousal, "calm": calm,
                     "EDA": eda_mean, "ACC_std": acc_std, "BVP": bvp_mean, "TEMP": temp_mean})
    return pd.DataFrame(rows)

# ----------------------- Sidebar Controls -----------------------
with st.sidebar:
    st.markdown("### ⚙️ 參數")
    win_sec  = st.slider("視窗秒數", 3, 20, 5, 1)
    step_sec = st.slider("步長秒數", 1, 5, 1, 1)
    ds_every = st.slider("顯示下採樣（每 N 點取 1）", 1, 32, 8, 1)
    smooth_ma = st.slider("平滑：移動平均（秒）", 0, 10, 4, 1)
    smooth_ema= st.slider("平滑：指數平滑（秒）", 0, 10, 3, 1)
    clip_pct  = st.slider("離群裁切（百分位）", 90, 100, 99, 1)
    st.markdown("---")
    st.caption("將本檔與 `combined_data.csv.xlsx` 放同資料夾後執行。")

# ----------------------- Load & Compute -----------------------
folder = os.path.abspath(os.path.dirname(__file__))
data_path = os.path.join(folder, DATA_FILENAME)
if not os.path.exists(data_path):
    st.error(f"找不到資料檔：{DATA_FILENAME}。")
    st.stop()

with st.spinner("讀取資料中…"):
    df = load_data(data_path)
with st.spinner("分析計算中…"):
    df_win = compute_windows(df, win_sec, step_sec)

# ----------------------- Top KPIs -----------------------
col_a, col_b, col_c, col_d = st.columns([1.2,1,1,1])
with col_a:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f'<div class="kpi">{df.shape[0]:,}</div><div class="kpi-label">總樣本（{df.shape[0]/FS:.1f}s）</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
with col_b:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f'<div class="kpi">{df_win.shape[0]:,}</div><div class="kpi-label">視窗數</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
with col_c:
    top_lab = df_win["label"].mode().iloc[0] if not df_win.empty else "-"
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f'<div class="kpi">{top_lab}</div><div class="kpi-label">最常見標籤</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
with col_d:
    dur = (df_win["t1"] - df_win["t0"]).to_numpy() if not df_win.empty else np.array([0.0])
    labels = df_win["label"].to_numpy() if not df_win.empty else np.array([])
    ratio = 0.0
    if labels.size>0:
        mask = labels=="緊張"
        ratio = 100.0 * float(dur[mask].sum()) / float(dur.sum())
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f'<div class="kpi">{ratio:0.1f}%</div><div class="kpi-label">緊張占比（時間）</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<hr/>", unsafe_allow_html=True)

# ----------------------- Utility -----------------------
def robust_norm(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * (mad if mad > 1e-9 else np.std(x) if np.std(x) > 1e-9 else 1.0)
    return (x - med) / scale

def moving_average_series(x: np.ndarray, sec: int, fs: int) -> np.ndarray:
    k = max(1, int(sec * fs));  x = x.astype(float)
    if k <= 1: return x
    kernel = np.ones(k) / k
    return np.convolve(x, kernel, mode="same")

def ema_series(x: np.ndarray, sec: int, fs: int) -> np.ndarray:
    n = max(1, int(sec * fs));  x = x.astype(float)
    if n <= 1: return x
    alpha = 2.0 / (n + 1.0)
    y = np.zeros_like(x); y[0] = x[0]
    for i in range(1, len(x)): y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y

def clip_percentile(x: np.ndarray, p: float) -> np.ndarray:
    lo = np.percentile(x, 100 - p); hi = np.percentile(x, p)
    return np.clip(x, lo, hi)


# ----------------------- Clean Plot Helpers (no fixed colors) -----------------------
def clean_line(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.3)
    ax.margins(x=0)

def qscale(arr, q=0.995):
    # scale y-limits to clip extreme spikes for nicer view
    lo = float(np.quantile(arr, 1-q))
    hi = float(np.quantile(arr, q))
    if lo == hi:
        lo, hi = lo-1, hi+1
    return lo, hi



# ======================== 美觀情緒曲線（單一圖表）========================
# 以 df_win 的 QHC（calm - stress）為主，做平滑＋上光暈＋面積填充
def gaussian_kernel(size: int, sigma: float):
    import numpy as np
    if size < 3: size = 3
    x = np.arange(size) - (size-1)/2
    k = np.exp(-0.5*(x/sigma)**2)
    k /= k.sum()
    return k

def smooth_gaussian(x: np.ndarray, secs: float, fs: int) -> np.ndarray:
    import numpy as np
    n = max(1, int(secs*fs))
    if n % 2 == 0: n += 1
    if n <= 3: return x
    k = gaussian_kernel(n, sigma=n/6.0)
    return np.convolve(x, k, mode="same")

def beautified_emotion_curve(df_win: pd.DataFrame, fs: int, smooth_sec: int, resample: int, title: str = "情緒曲線（美觀版）"):
    import numpy as np
    import matplotlib.pyplot as plt

    if df_win.empty:
        fig, ax = plt.subplots(figsize=(12.5, 3.8))
        ax.text(0.5, 0.5, "沒有資料可繪製", ha="center", va="center")
        clean_line(ax)
        return fig

    # 以 QHC = calm - stress 為曲線基底
    t0 = df_win["t0"].to_numpy()
    qhc_raw = (df_win["calm"].to_numpy() - df_win["stress"].to_numpy())

    # 重新取樣到更細的時間軸（避免鋸齒）
    t_dense = np.linspace(t0.min(), t0.max(), max(200, int(len(t0)*resample)))
    qhc_dense = np.interp(t_dense, t0, qhc_raw)

    # 高斯平滑
    qhc_smooth = smooth_gaussian(qhc_dense, smooth_sec, fs=fs)

    # 標準化到適合視覺的範圍（不影響相對波形）
    qhc = (qhc_smooth - np.median(qhc_smooth))
    denom = np.median(np.abs(qhc)) * 1.4826
    denom = denom if denom > 1e-6 else (np.std(qhc) if np.std(qhc) > 1e-6 else 1.0)
    qhc /= denom

    # 建立圖表（單一圖；線條有光暈、面積填充，正負區域分開）
    fig, ax = plt.subplots(figsize=(12.5, 4.2))

    # 光暈（先畫一條更粗更淡的線，再畫主線）
    ax.plot(t_dense, qhc, linewidth=6.0, alpha=0.20, solid_capstyle="round", antialiased=True)
    ax.plot(t_dense, qhc, linewidth=2.8, alpha=0.95, solid_capstyle="round", antialiased=True)

    # 面積：正值與負值分開填充，增加層次（不指定顏色，沿用預設色）
    ax.fill_between(t_dense, 0, np.maximum(qhc, 0), alpha=0.18, interpolate=True)
    ax.fill_between(t_dense, 0, np.minimum(qhc, 0), alpha=0.10, interpolate=True)

    # 基準線
    ax.axhline(0, linestyle="--", linewidth=1.0, alpha=0.6)

    # 只留左下框線＋格線
    clean_line(ax)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("QHC（平滑/標準化）")
    ax.set_title(title, pad=10)

    # 自動縮放：避免被極端點拉歪
    lo, hi = qscale(qhc)
    ax.set_ylim(lo, hi)
    ax.margins(x=0)

    return fig

# ----------------------- Tabs -----------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🌈 總覽圖", "🎨 情緒曲線（美觀）", "📈 感測訊號", "📊 指標/時間軸", "📋 視窗表"])


with tab1:
    st.markdown("#### QHC 總覽（粉紅主線 + 面積）")
    # Prepare signals
    t = df["t"].to_numpy()
    BVP = df["BVP"].to_numpy(); EDA = df["EDA"].to_numpy()
    TEMP= df["TEMP"].to_numpy(); ACCm= df["ACC|m|"].to_numpy()

    # Clip outliers
    BVP = clip_percentile(BVP, clip_pct); EDA = clip_percentile(EDA, clip_pct)
    TEMP= clip_percentile(TEMP, clip_pct); ACCm= clip_percentile(ACCm, clip_pct)

    # Smooth
    for name, arr in [("BVP",BVP),("EDA",EDA),("TEMP",TEMP),("ACCm",ACCm)]:
        pass
    BVP = ema_series(moving_average_series(BVP, smooth_ma, FS), smooth_ema, FS)
    EDA = ema_series(moving_average_series(EDA, smooth_ma, FS), smooth_ema, FS)
    TEMP= ema_series(moving_average_series(TEMP, smooth_ma, FS), smooth_ema, FS)
    ACCm= ema_series(moving_average_series(ACCm, smooth_ma, FS), smooth_ema, FS)

    # Normalize to ±100
    BVPn  = robust_norm(BVP)  * 100.0
    EDAn  = robust_norm(EDA)  * 100.0
    TEMPn = robust_norm(TEMP) * 100.0
    ACCmn = robust_norm(ACCm) * 100.0

    # QHC (calm - stress) interp to sample
    if not df_win.empty:
        t_mid = 0.5*(df_win["t0"].to_numpy()+df_win["t1"].to_numpy())
        qhc_raw = (df_win["calm"].to_numpy() - df_win["stress"].to_numpy())
        from numpy import interp
        QHCn = robust_norm(qhc_raw) * 100.0
        QHC  = interp(t, t_mid, QHCn, left=QHCn[0], right=QHCn[-1])
    else:
        QHC = np.zeros_like(t)

    # Downsample for display
    t = t[::ds_every]; BVPn=BVPn[::ds_every]; EDAn=EDAn[::ds_every]; TEMPn=TEMPn[::ds_every]; ACCmn=ACCmn[::ds_every]; QHC=QHC[::ds_every]

    # Colors
    color_qhc = "#e91e63"; color_acc = "#7f8c8d"; color_temp= "#2ecc71"; color_eda = "#f39c12"; color_bvp = "#3498db"

    fig, ax = plt.subplots(figsize=(12.5, 4))
    ax.plot(t, BVPn,  linestyle="--", linewidth=1.2, label="HR (norm)")
    ax.plot(t, EDAn,  linestyle="--", linewidth=1.2, label="EDA (norm)")
    ax.plot(t, TEMPn, linestyle="--", linewidth=1.2, label="TEMP (norm)")
    ax.plot(t, ACCmn, linestyle=(0,(4,4)), linewidth=1.2, label="ACC (norm)")

    ax.plot(t, QHC, linewidth=2.6, label="QHC")
    ax.fill_between(t, 0.0, QHC, alpha=0.16)
    ax.axhline(0.0, linestyle="--", linewidth=1.0, alpha=0.6)

    clean_line(ax)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Normalized；QHC 尺度")
    lo, hi = qscale(np.concatenate([BVPn, EDAn, TEMPn, ACCmn, QHC]))
    ax.set_ylim(lo, hi)
    ax.legend(loc="upper right", ncol=5, frameon=False)
    st.pyplot(fig, clear_figure=True)

with tab2:
    st.markdown("#### 感測訊號（乾淨版）")
    ds = df.iloc[::ds_every, :]
    for name in ["BVP","EDA","TEMP","ACC|m|"]:
        fig, ax = plt.subplots(figsize=(12, 2.8))
        y = ds[name].to_numpy()
        ax.plot(ds["t"].to_numpy(), y, linewidth=1.2)
        clean_line(ax)
        lo, hi = qscale(y)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Time (s)"); ax.set_ylabel(name)
        st.pyplot(fig, clear_figure=True)

with tab3:
    st.markdown("#### 指標（緊張度 / 亢奮 / 平靜）與標籤時間軸")
    # Curves
    fig5, ax5 = plt.subplots(figsize=(12, 2.6))
    t0 = df_win["t0"].to_numpy()
    s = df_win["stress"].to_numpy(); a = df_win["arousal"].to_numpy(); c = df_win["calm"].to_numpy()
    ax5.plot(t0, s, linewidth=1.6, label="緊張度")
    ax5.plot(t0, a, linewidth=1.6, label="亢奮")
    ax5.plot(t0, c, linewidth=1.6, label="平靜")
    clean_line(ax5)
    lo, hi = qscale(np.concatenate([s, a, c]))
    ax5.set_ylim(lo, hi)
    ax5.set_xlabel("Time (s)"); ax5.set_ylabel("Score (z-weighted)"); ax5.legend(frameon=False)
    st.pyplot(fig5, clear_figure=True)

    # Label timeline
    st.markdown("##### 標籤時間軸")
    fig6, ax6 = plt.subplots(figsize=(12, 1.3))
    ax6.set_ylim(0, 1); ax6.set_yticks([]); ax6.set_xlabel("Time (s)")
    for _, r in df_win.iterrows():
        ax6.plot([r["t0"], r["t1"]], [0.5, 0.5], linewidth=10)
    clean_line(ax6)
    st.pyplot(fig6, clear_figure=True)

with tab4:
    st.markdown("#### 視窗表 & 匯出")
    st.dataframe(df_win.head(1000))
    csv = df_win.to_csv(index=False).encode("utf-8-sig")
    st.download_button("下載 CSV", data=csv, file_name="emotion_windows.csv", mime="text/csv")
