# -*- coding: utf-8 -*-
# QHC Auto-Play (影片風格版)
# ------------------------------------------------------------
# 用法：將本檔與 combined_data.csv.xlsx 放同資料夾，然後
#   streamlit run emotion_autoplay.py
# 或雙擊旁邊的 run_emotion_autoplay.bat（若有）
#
# 特色：
# - 自動播放（可暫停），每步掃過一個滑動視窗
# - 視覺風格接近示範影片：深色底、粉紅主線 + 面積、發光、柔順
# - 只顯示「目前視窗 ± 片段歷史」的曲線（不一次塞滿畫面）
# - 可調 FPS、平滑秒數、視窗秒數/步長、歷史秒數
#
# 需要套件：streamlit, numpy, pandas, openpyxl, matplotlib

import os, time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from openpyxl import load_workbook

FS = 64
DATA_FILENAME = "combined_data.csv.xlsx"

# -------------------- Streamlit 基本設定 --------------------
st.set_page_config(page_title="QHC Auto-Play（影片風格）", layout="wide", initial_sidebar_state="expanded")

# -------------------- 資料讀取 --------------------
def iter_xlsx_rows(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    need = ["BVP","EDA","TEMP","ACC X","ACC Y","ACC Z"]
    idx = {h:i for i,h in enumerate(header)}
    if not all(h in idx for h in need):
        st.error(f"XLSX 欄位需包含：{need}；目前是：{header}")
        st.stop()
    for row in ws.iter_rows(min_row=2, values_only=True):
        vals = [row[idx[h]] for h in need]
        if any(v is None for v in vals): 
            continue
        yield tuple(float(v) for v in vals)

@st.cache_data(show_spinner=True)
def load_data(full_path):
    bvp, eda, temp, ax, ay, az = [], [], [], [], [], []
    for BVP, EDA, TEMP, X, Y, Z in iter_xlsx_rows(full_path):
        bvp.append(BVP); eda.append(EDA); temp.append(TEMP)
        ax.append(X); ay.append(Y); az.append(Z)
    n = len(bvp); t = np.arange(n)/FS
    accm = np.sqrt(np.square(ax) + np.square(ay) + np.square(az))
    return pd.DataFrame({"t":t,"BVP":bvp,"EDA":eda,"TEMP":temp,"ACC|m|":accm})

def baseline_stats(x, base_n):
    base = x[:max(1, min(len(x), base_n))]
    mu = float(np.mean(base)); sd = float(np.std(base)); sd = 1.0 if sd<=1e-9 else sd
    return mu, sd

@st.cache_data(show_spinner=True)
def compute_windows(df, win_sec, step_sec):
    fs = FS; win = int(win_sec*fs); step = int(step_sec*fs); n = df.shape[0]
    if n < win: return pd.DataFrame()
    x_bvp = df["BVP"].to_numpy(); x_eda = df["EDA"].to_numpy()
    x_temp= df["TEMP"].to_numpy(); x_acc = df["ACC|m|"].to_numpy()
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
        rows.append({"t0": start/fs, "t1": end/fs, "stress": stress, "arousal": arousal, "calm": calm})
    return pd.DataFrame(rows)

# -------------------- 美觀工具 --------------------
def gaussian_kernel(size, sigma):
    x = np.arange(size) - (size-1)/2
    k = np.exp(-0.5*(x/sigma)**2)
    k /= k.sum()
    return k

def smooth_gaussian(x, secs, fs):
    n = max(3, int(secs*fs))
    if n % 2 == 0: n += 1
    k = gaussian_kernel(n, sigma=n/6.0)
    return np.convolve(x, k, mode="same")

def clean_axes(ax, bg="#101422", fg="#e8ecf8"):
    ax.set_facecolor(bg)
    for s in ["top","right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(fg)
    ax.spines["bottom"].set_color(fg)
    ax.tick_params(colors=fg, labelsize=10)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.20, color="#7f8c8d")
    ax.margins(x=0)

def qscale(arr, q=0.995):
    arr = np.asarray(arr)
    if arr.size == 0:
        return -1, 1
    lo = float(np.quantile(arr, 1-q)); hi = float(np.quantile(arr, q))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = (np.nanmin(arr), np.nanmax(arr)) if arr.size>0 else (-1,1)
        if lo == hi:
            lo, hi = lo-1, hi+1
    return lo, hi

# -------------------- 檔案路徑 --------------------
folder = os.path.abspath(os.path.dirname(__file__))
data_path = os.path.join(folder, DATA_FILENAME)
if not os.path.exists(data_path):
    st.error(f"找不到資料檔：{DATA_FILENAME}")
    st.stop()

# -------------------- 側邊控制 --------------------
with st.sidebar:
    st.markdown("### 🎬 播放控制")
    win_sec  = st.slider("視窗秒數", 5, 60, 20, 5)
    step_sec = st.slider("步長秒數", 1, 10, 2, 1)
    hist_sec = st.slider("歷史秒數（顯示過去尾巴）", 0, 60, 10, 5)
    smooth_s = st.slider("平滑（秒）", 1, 12, 6, 1)
    fps      = st.slider("FPS（步/秒）", 1, 15, 6, 1)
    st.markdown("---")
    auto  = st.toggle("自動播放", value=True)
    reset = st.button("↩ 重置到開頭")

df = load_data(data_path)
df_win = compute_windows(df, win_sec, step_sec)

# 狀態
if "cursor" not in st.session_state or reset:
    st.session_state.cursor = 0

total = df_win.shape[0]
st.write(f"總視窗：**{total}**")
if total == 0:
    st.stop()

# 自動播放
if auto:
    st.session_state.cursor = (st.session_state.cursor + 1) % total
    time.sleep(1.0/float(max(1,fps)))
    st.rerun()

# 目前視窗
i = int(st.session_state.cursor)
i = max(0, min(total-1, i))
t0 = float(df_win.iloc[i]["t0"]); t1 = float(df_win.iloc[i]["t1"])

# 建立 QHC 並插值到細時間軸（僅取「目前視窗 ± 歷史秒數」的範圍）
t_mid = 0.5*(df_win["t0"].to_numpy() + df_win["t1"].to_numpy())
qhc_raw = (df_win["calm"].to_numpy() - df_win["stress"].to_numpy())

x0 = t0 - float(hist_sec); x1 = t1
x0 = max(x0, t_mid.min())

# 擷取需要的片段（多取幾個點避免邊緣鋸齒）
mask_seg = (t_mid >= x0 - 2*step_sec) & (t_mid <= x1 + 2*step_sec)
t_seg = t_mid[mask_seg]; q_seg = qhc_raw[mask_seg]
if t_seg.size < 3:
    t_seg = t_mid; q_seg = qhc_raw

# 高密度插值 + 高斯平滑
t_dense = np.linspace(x0, x1, max(300, int((x1-x0)*8)))
q_dense = np.interp(t_dense, t_seg, q_seg)
q_dense = smooth_gaussian(q_dense, smooth_s, FS)

# robust scale（不影響相對形狀）
med = np.median(q_dense); mad = np.median(np.abs(q_dense - med))
scale = 1.4826*(mad if mad>1e-9 else np.std(q_dense) if np.std(q_dense)>1e-9 else 1.0)
q_view = (q_dense - med) / scale

# -------------------- 影片風格繪圖 --------------------
bg = "#0f1428"       # 深藍夜色
fg = "#e8ecf8"       # 柔白字
pink = "#ff2d6b"     # 主線粉紅（接近影片調性）
pink_soft = "#ff2d6b"

fig, ax = plt.subplots(figsize=(12.8, 4.6))
fig.patch.set_facecolor(bg)

# 面積（先畫，層次在下）
ax.fill_between(t_dense, 0, np.maximum(q_view,0), color=pink_soft, alpha=0.18, interpolate=True)
ax.fill_between(t_dense, 0, np.minimum(q_view,0), color=pink_soft, alpha=0.10, interpolate=True)

# 發光外圈 + 主線（圓角）
ax.plot(t_dense, q_view, linewidth=7.0, color=pink, alpha=0.20, solid_capstyle="round", antialiased=True)
ax.plot(t_dense, q_view, linewidth=3.2, color=pink, alpha=0.95, solid_capstyle="round", antialiased=True)

# 基準虛線
ax.axhline(0, linestyle="--", linewidth=1.0, color="#9aa3b2", alpha=0.7)

# 美化座標
clean_axes(ax, bg=bg, fg=fg)
ax.set_xlabel("Time (s)")
ax.set_ylabel("QHC（影片風格）")
lo, hi = qscale(q_view)
ax.set_ylim(lo, hi)
ax.set_title(f"Auto-Play  |  {t0:.1f}s → {t1:.1f}s", color=fg, pad=10)

st.pyplot(fig, clear_figure=True)

# 控制列
c1, c2, c3 = st.columns([1,1,6])
with c1:
    if st.button("⏮ 上一段"):
        st.session_state.cursor = (i-1) % total
        st.rerun()
with c2:
    if st.button("⏭ 下一段"):
        st.session_state.cursor = (i+1) % total
        st.rerun()
