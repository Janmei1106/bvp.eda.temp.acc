# -*- coding: utf-8 -*-
# Streamlit 「慢慢播放」— 修正版（st.rerun + 安全繪圖）
# Run: streamlit run emotion_viz_player_fixed.py
#
# 放在含有 combined_data.csv.xlsx 的資料夾

import os, time
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from openpyxl import load_workbook

FS = 64
DATA_FILENAME = "combined_data.csv.xlsx"

st.set_page_config(page_title="QHC 播放版（修正）", layout="wide", initial_sidebar_state="expanded")

# --------- Data IO ---------
def iter_xlsx_rows(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    need = ["BVP","EDA","TEMP","ACC X","ACC Y","ACC Z"]
    idx = {h:i for i,h in enumerate(header)}
    if not all(h in idx for h in need):
        st.error(f"欄位需包含：{need}，目前是：{header}")
        st.stop()
    for row in ws.iter_rows(min_row=2, values_only=True):
        vals = [row[idx[h]] for h in need]
        if any(v is None for v in vals): continue
        yield tuple(float(v) for v in vals)

@st.cache_data(show_spinner=True)
def load_data(path):
    bvp, eda, temp, ax, ay, az = [], [], [], [], [], []
    for BVP, EDA, TEMP, X, Y, Z in iter_xlsx_rows(path):
        bvp.append(BVP); eda.append(EDA); temp.append(TEMP); ax.append(X); ay.append(Y); az.append(Z)
    n = len(bvp); t = np.arange(n)/FS
    accm = np.sqrt(np.square(ax)+np.square(ay)+np.square(az))
    df = pd.DataFrame({"t":t,"BVP":bvp,"EDA":eda,"TEMP":temp,"ACC|m|":accm})
    return df

def baseline_stats(x, base_n):
    base = x[:max(1, min(len(x), base_n))]
    mu = float(np.mean(base)); sd = float(np.std(base));  sd = 1.0 if sd <= 1e-9 else sd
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

# --------- Aesthetic helpers ---------
def gaussian_kernel(size, sigma):
    x = np.arange(size) - (size-1)/2
    k = np.exp(-0.5*(x/sigma)**2); k /= k.sum()
    return k

def smooth_gaussian(x, secs, fs):
    n = max(3, int(secs*fs))
    if n % 2 == 0: n += 1
    k = gaussian_kernel(n, sigma=n/6.0)
    return np.convolve(x, k, mode="same")

def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25)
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

# --------- UI ---------
folder = os.path.abspath(os.path.dirname(__file__))
data_path = os.path.join(folder, DATA_FILENAME)
if not os.path.exists(data_path):
    st.error(f"找不到資料檔：{DATA_FILENAME}")
    st.stop()

with st.sidebar:
    st.markdown("### ⏯️ 播放控制")
    win_sec  = st.slider("視窗秒數", 5, 60, 20, 5)
    step_sec = st.slider("步長秒數", 1, 10, 2, 1)
    smooth_s = st.slider("平滑（秒）", 1, 12, 6, 1)
    resample = st.slider("重取樣倍數（畫面更順）", 2, 12, 6, 1)
    fps = st.slider("自動播放速度（步/秒）", 1, 10, 3, 1)
    show_components = st.checkbox("疊加 HR/EDA/TEMP/ACC（標準化虛線）", value=False)
    st.markdown("---")
    play = st.toggle("自動播放")
    reset = st.button("↩ 重置")

df = load_data(data_path)
df_win = compute_windows(df, win_sec, step_sec)

# 播放狀態
if "cursor" not in st.session_state or reset:
    st.session_state.cursor = 0

# 設定目前視窗
total = df_win.shape[0]
st.write(f"總視窗：**{total}**")
if total == 0:
    st.stop()

# 自動播放
if play:
    st.session_state.cursor = (st.session_state.cursor + 1) % total
    time.sleep(1.0/float(max(1,fps)))
    st.rerun()

# 目前視窗的時間區間
i = int(st.session_state.cursor)
i = max(0, min(total-1, i))
t0 = float(df_win.iloc[i]["t0"]); t1 = float(df_win.iloc[i]["t1"])

# 以 QHC 為主，擷取 i 附近的一段做插值（避免全量計算）
t_mid = 0.5*(df_win["t0"].to_numpy() + df_win["t1"].to_numpy())
qhc_raw = (df_win["calm"].to_numpy() - df_win["stress"].to_numpy())
Nspan = max(5, int(8 * (60/ max(1e-6, step_sec))))  # 周邊窗口數
i0 = max(0, i - Nspan); i1 = min(total-1, i + Nspan)
t_seg = t_mid[i0:i1+1]; q_seg = qhc_raw[i0:i1+1]

# 防呆：如果切片太小，直接退回全域插值
if t_seg.size < 3:
    t_seg = t_mid; q_seg = qhc_raw

t_dense = np.linspace(t_seg.min(), t_seg.max(), max(300, int(len(t_seg)*resample)))
q_dense = np.interp(t_dense, t_seg, q_seg)
q_dense = smooth_gaussian(q_dense, smooth_s, FS)

# 顯示區間：目前視窗前後加 padding
pad = max(0.2 * (t1 - t0), 1.0)
x0, x1 = t0 - pad, t1 + pad
mask = (t_dense >= x0) & (t_dense <= x1)
t_show = t_dense[mask]; q_show = q_dense[mask]

# 如果遮罩結果為空，改用最近 2 秒範圍兜底，避免空圖
if t_show.size < 3:
    center = 0.5*(t0+t1)
    x0, x1 = center - max(1.0,(t1-t0)), center + max(1.0,(t1-t0))
    mask = (t_dense >= x0) & (t_dense <= x1)
    t_show = t_dense[mask]; q_show = q_dense[mask]

# 畫圖（單一圖，光暈＋面積，僅顯示這段）
fig, ax = plt.subplots(figsize=(12.5, 4.2))
if t_show.size >= 2:
    ax.plot(t_show, q_show, linewidth=6.0, alpha=0.20, solid_capstyle="round", antialiased=True)
    ax.plot(t_show, q_show, linewidth=2.8, alpha=0.95, solid_capstyle="round", antialiased=True)
    ax.fill_between(t_show, 0, np.maximum(q_show, 0), alpha=0.18, interpolate=True)
    ax.fill_between(t_show, 0, np.minimum(q_show, 0), alpha=0.10, interpolate=True)
else:
    ax.text(0.5, 0.5, "此區段無有效點可顯示", ha="center", va="center")

ax.axhline(0, linestyle="--", linewidth=1.0, alpha=0.6)

# 疊加元件
if show_components:
    center = 0.5*(t0+t1)
    halfwin = max(5.0, (t1-t0)*0.75)
    m2 = (df["t"] >= center-halfwin) & (df["t"] <= center+halfwin)
    t_raw = df.loc[m2,"t"].to_numpy()
    def rnorm(x):
        med = np.median(x); mad = np.median(np.abs(x-med)); scale = 1.4826*(mad if mad>1e-9 else np.std(x) if np.std(x)>1e-9 else 1.0)
        return (x - med)/scale
    for name in ["BVP","EDA","TEMP","ACC|m|"]:
        y = rnorm(df.loc[m2, name].to_numpy())
        ax.plot(t_raw, y, linestyle="--", linewidth=1.0, alpha=0.7, label=f"{name} (norm)")
    ax.legend(loc="upper right", ncol=4, frameon=False)

clean_axes(ax)
lo, hi = qscale(q_show)
ax.set_ylim(lo, hi)
ax.set_xlabel("Time (s)")
ax.set_ylabel("QHC（平滑/標準化）")
ax.set_title(f"情緒曲線（第 {i+1}/{total} 視窗：{t0:.1f}s – {t1:.1f}s）", pad=8)
st.pyplot(fig, clear_figure=True)

# 控制列（單步播放）
col1, col2, col3, col4 = st.columns([1,1,6,1])
with col1:
    if st.button("⏮ 上一段"):
        st.session_state.cursor = (i-1) % total
        st.rerun()
with col2:
    if st.button("⏭ 下一段"):
        st.session_state.cursor = (i+1) % total
        st.rerun()
with col4:
    st.write(f"目前：{i+1}/{total}")

st.caption("提示：開啟「自動播放」後，系統每步前進一個視窗，不會一次把全資料畫出，畫面更簡潔順暢。")
