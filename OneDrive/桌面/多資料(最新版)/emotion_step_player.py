# -*- coding: utf-8 -*-
# Emotion Step Player — 一筆一筆跑出來 + 下方資訊卡
# Run:
#   streamlit run emotion_step_player.py
#
# 放在含有 combined_data.csv.xlsx 的資料夾

import os, time, math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from openpyxl import load_workbook

FS = 64
DATA_FILENAME = "combined_data.csv.xlsx"

st.set_page_config(page_title="Emotion Step Player", layout="wide", initial_sidebar_state="expanded")

# ---------------- Data IO ----------------
def iter_xlsx_rows(path):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    header = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    need = ["BVP","EDA","TEMP","ACC X","ACC Y","ACC Z"]
    idx = {h:i for h,i in enumerate(header)}
    # 轉回字典標頭：
    idx = {h:i for i,h in enumerate(header)}
    if not all(h in idx for h in need):
        st.error(f"欄位需包含：{need}，目前是：{header}")
        st.stop()
    for row in ws.iter_rows(min_row=2, values_only=True):
        vals = [row[idx[h]] for h in need]
        if any(v is None for v in vals): 
            continue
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
    mu = float(np.mean(base)); sd = float(np.std(base)); sd = 1.0 if sd<=1e-9 else sd
    return mu, sd

def label_rules(zE, zA, zB, zT, stress, arousal, calm):
    if stress > 1.2:
        return "緊張"
    elif arousal > 1.0 and zA > 0.5:
        return "興奮/激動"
    elif calm > 0.8 and zA < -0.3 and zE < 0.0:
        return "放鬆"
    elif (zB < -0.6 and zT < -0.3) or (calm > 0.3 and zB < -0.3):
        return "疲勞/低喚醒"
    else:
        return "專注/平穩"

@st.cache_data(show_spinner=True)
def compute_windows(df, win_sec, step_sec):
    fs = FS; win = int(win_sec*fs); step = int(step_sec*fs); n = df.shape[0]
    if n < win:
        return pd.DataFrame(columns=["t0","t1","label","stress","arousal","calm","EDA","ACC_std","BVP","TEMP"])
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
        lab = label_rules(zE,zA,zB,zT,stress,arousal,calm)
        rows.append({"t0": start/fs, "t1": end/fs, "t_mid": (start+end)/(2*fs),
                     "label": lab, "stress": stress, "arousal": arousal, "calm": calm,
                     "EDA": eda_mean, "ACC_std": acc_std, "BVP": bvp_mean, "TEMP": temp_mean})
    return pd.DataFrame(rows)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### ⏩ 播放設定")
    win_sec  = st.slider("視窗秒數", 3, 30, 8, 1)
    step_sec = st.slider("步長秒數", 1, 10, 2, 1)
    smooth_s = st.slider("平滑秒數（高斯）", 1, 10, 4, 1)
    speed    = st.slider("播放速度（視窗/秒）", 1, 20, 8, 1)
    show_tail= st.slider("顯示尾巴長度（已繪點數）", 10, 800, 200, 10)
    auto     = st.toggle("自動播放", value=True)
    reset    = st.button("↩ 重置到 0")

# ---------------- Load & Compute ----------------
folder = os.path.abspath(os.path.dirname(__file__))
data_path = os.path.join(folder, DATA_FILENAME)
if not os.path.exists(data_path):
    st.error(f"找不到資料檔：{DATA_FILENAME}")
    st.stop()

df = load_data(data_path)
df_win = compute_windows(df, win_sec, step_sec)
total = df_win.shape[0]
st.write(f"總視窗：**{total}**")

if total == 0:
    st.stop()

# ---------------- State ----------------
if "k" not in st.session_state or reset:
    st.session_state.k = 1  # 目前已畫到第 k 筆（1-based）

k = st.session_state.k
k = max(1, min(total, k))

# 曲線採用 QHC = calm - stress
qhc_raw = (df_win["calm"].to_numpy() - df_win["stress"].to_numpy())
t_mid   = df_win["t_mid"].to_numpy()

# 高斯平滑（用秒 → 相當於 N 視窗）
def smooth_gaussian(x, secs):
    n = max(3, int(secs))  # 因為我們在視窗層級上播放，用秒 ~ 視窗個數
    if n % 2 == 0: n += 1
    g = np.exp(-0.5*((np.arange(n)-(n-1)/2)/(n/6.0))**2)
    g /= g.sum()
    return np.convolve(x, g, mode="same")

qhc = smooth_gaussian(qhc_raw, smooth_s)

# Robust 標準化成適合視覺的尺度
med = np.median(qhc); mad = np.median(np.abs(qhc - med))
scale = 1.4826*(mad if mad>1e-9 else (np.std(qhc) if np.std(qhc)>1e-9 else 1.0))
qhc_v = (qhc - med)/scale

# 只畫「前 k 筆」，尾巴顯示最近 show_tail 筆
m_tail = max(1, int(show_tail))
idx0 = max(0, k - m_tail)
x = t_mid[idx0:k]; y = qhc_v[idx0:k]

# --------- 主圖（一筆一筆跑出） ---------
fig, ax = plt.subplots(figsize=(12.8, 4.6))
# 面積 + 主線（圓角、光暈）
if x.size >= 2:
    ax.fill_between(x, 0, np.maximum(y,0), alpha=0.15, interpolate=True)
    ax.fill_between(x, 0, np.minimum(y,0), alpha=0.08, interpolate=True)
    ax.plot(x, y, linewidth=6.0, alpha=0.18, solid_capstyle="round", antialiased=True)
    ax.plot(x, y, linewidth=2.6, alpha=0.95, solid_capstyle="round", antialiased=True)
ax.axhline(0, linestyle="--", linewidth=1.0, alpha=0.6)
# 美化座標
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25)
ax.margins(x=0)
# y-limits：分位數縮放
def qlim(a, q=0.995):
    if a.size == 0: return (-1,1)
    lo = float(np.quantile(a, 1-q)); hi = float(np.quantile(a, q))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = (np.nanmin(a), np.nanmax(a))
        if lo == hi: lo, hi = lo-1, hi+1
    return (lo, hi)
lo, hi = qlim(y) if y.size>2 else (-2,2)
ax.set_ylim(lo, hi)
ax.set_xlabel("Time (s)"); ax.set_ylabel("QHC（標準化）")
ax.set_title("情緒曲線（逐點播放）", pad=8)
st.pyplot(fig, clear_figure=True)

# --------- 下方資訊卡（當前 k 視窗） ---------
info = df_win.iloc[k-1]
label = info["label"]; stress = float(info["stress"]); arousal = float(info["arousal"]); calm = float(info["calm"])
EDA = float(info["EDA"]); ACCs = float(info["ACC_std"]); BVP = float(info["BVP"]); TEMP = float(info["TEMP"])

# 四格卡片
c1,c2,c3,c4 = st.columns(4)
def card(container, title, value, sub):
    container.markdown(f"""
    <div style="padding:14px 16px;border-radius:14px;border:1px solid rgba(0,0,0,.08)">
      <div style="font-size:12px;color:#7a8798">{title}</div>
      <div style="font-size:28px;font-weight:700;line-height:1.2">{value}</div>
      <div style="font-size:12px;color:#7a8798;margin-top:4px">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

card(c1, "狀態標籤", label, f"{info['t0']:.1f}s – {info['t1']:.1f}s")
card(c2, "緊張度 / 亢奮 / 平靜", f"{stress:+.2f} / {arousal:+.2f} / {calm:+.2f}", "z-score 組合")
card(c3, "EDA / ACC_std", f"{EDA:.4f} / {ACCs:.4f}", "視窗平均 / 標準差")
card(c4, "BVP / TEMP", f"{BVP:.4f} / {TEMP:.3f}", "視窗平均")

# 下載此刻片段 CSV（前 k 視窗）
csv = df_win.iloc[:k].to_csv(index=False).encode("utf-8-sig")
st.download_button("下載目前已播放視窗 CSV", data=csv, file_name="played_windows.csv", mime="text/csv")

# --------- 播放控制（自動或手動） ---------
colA,colB,colC = st.columns([1,1,6])
with colA:
    if st.button("⏮ 上一筆"):
        st.session_state.k = max(1, k-1)
        st.rerun()
with colB:
    if st.button("⏭ 下一筆"):
        st.session_state.k = min(total, k+1)
        st.rerun()
with colC:
    st.write(f"目前：{k}/{total}")

# 自動播放（逐點）
if auto:
    st.session_state.k = k + 1 if k < total else 1
    time.sleep(1.0/float(max(1,speed)))
    st.rerun()
