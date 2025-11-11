# -*- coding: utf-8 -*-
# Emotion Step Player PLUS — 逐點播放 + 與四項感測的關聯
# Run:
#   streamlit run emotion_step_player_plus.py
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

st.set_page_config(page_title="Emotion Step Player PLUS", layout="wide", initial_sidebar_state="expanded")

# ---------------- Data IO ----------------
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
        return pd.DataFrame(columns=["t0","t1","t_mid","label","stress","arousal","calm","EDA","ACC_std","BVP","TEMP"])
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

# ------------- Utils -------------
def smooth_gaussian(x, points):
    n = max(3, int(points))
    if n % 2 == 0: n += 1
    g = np.exp(-0.5*((np.arange(n)-(n-1)/2)/(n/6.0))**2)
    g /= g.sum()
    return np.convolve(x, g, mode="same")

def robust_norm(x):
    med = np.median(x); mad = np.median(np.abs(x-med))
    scale = 1.4826*(mad if mad>1e-9 else (np.std(x) if np.std(x)>1e-9 else 1.0))
    return (x - med)/scale

def qlim(a, q=0.995):
    a = np.asarray(a)
    if a.size == 0: return (-1,1)
    lo = float(np.quantile(a, 1-q)); hi = float(np.quantile(a, q))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo==hi:
        lo, hi = (np.nanmin(a), np.nanmax(a))
        if lo==hi: lo, hi = lo-1, hi+1
    return (lo, hi)

# ------------- Sidebar -------------
with st.sidebar:
    st.markdown("### ▶ 逐點播放設定")
    win_sec  = st.slider("視窗秒數", 3, 30, 8, 1)
    step_sec = st.slider("步長秒數", 1, 10, 2, 1)
    smooth_pts = st.slider("平滑點數（視窗級）", 1, 21, 5, 2)
    speed    = st.slider("播放速度（視窗/秒）", 1, 20, 10, 1)
    tail_pts = st.slider("尾巴長度（已繪視窗數）", 10, 800, 200, 10)
    show_refs= st.checkbox("在主圖疊加四項感測（標準化虛線）", value=True)
    st.markdown("---")
    auto     = st.toggle("自動播放", value=True)
    reset    = st.button("↩ 重置到 0")

# ------------- Load & Compute -------------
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

# ------------- State -------------
if "k" not in st.session_state or reset:
    st.session_state.k = 1

k = int(st.session_state.k)
k = max(1, min(total, k))

# 主曲線：QHC
qhc_raw = (df_win["calm"].to_numpy() - df_win["stress"].to_numpy())
t_mid   = df_win["t_mid"].to_numpy()
qhc     = smooth_gaussian(qhc_raw, smooth_pts)
qhc_v   = robust_norm(qhc)

# 只畫到第 k 筆（尾巴顯示最近 tail_pts 筆）
i0 = max(0, k - int(tail_pts))
x = t_mid[i0:k]; y = qhc_v[i0:k]

# ------------- 主圖（與四項的關係） -------------
fig, ax = plt.subplots(figsize=(12.8, 4.6))
if x.size >= 2:
    # 面積 + 主線（圓角）
    ax.fill_between(x, 0, np.maximum(y,0), alpha=0.15, interpolate=True)
    ax.fill_between(x, 0, np.minimum(y,0), alpha=0.08, interpolate=True)
    ax.plot(x, y, linewidth=6.0, alpha=0.18, solid_capstyle="round", antialiased=True)
    ax.plot(x, y, linewidth=2.6, alpha=0.95, solid_capstyle="round", antialiased=True)

# 疊加四項感測（標準化虛線），取同一段（i0:k）
if show_refs and x.size >= 2:
    seg = slice(i0, k)
    b = robust_norm(df_win["BVP"].to_numpy()[seg])
    e = robust_norm(df_win["EDA"].to_numpy()[seg])
    t = robust_norm(df_win["TEMP"].to_numpy()[seg])
    a = robust_norm(df_win["ACC_std"].to_numpy()[seg])
    tx = t_mid[seg]
    ax.plot(tx, b, linestyle="--", linewidth=1.0, alpha=0.8, label="HR proxy (BVP, norm)")
    ax.plot(tx, e, linestyle="--", linewidth=1.0, alpha=0.8, label="EDA (norm)")
    ax.plot(tx, t, linestyle="--", linewidth=1.0, alpha=0.8, label="TEMP (norm)")
    ax.plot(tx, a, linestyle=(0,(4,4)), linewidth=1.0, alpha=0.9, label="ACC std (norm)")
    ax.legend(loc="upper right", ncol=4, frameon=False)

ax.axhline(0, linestyle="--", linewidth=1.0, alpha=0.6)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25)
ax.margins(x=0)
lo, hi = qlim(y) if y.size>2 else (-2,2)
ax.set_ylim(lo, hi)
ax.set_xlabel("Time (s)"); ax.set_ylabel("QHC（標準化）")
ax.set_title("情緒曲線（逐點播放）— 與 HR/EDA/TEMP/ACC 的對照", pad=8)
st.pyplot(fig, clear_figure=True)

# ------------- 下方關聯資訊 -------------
# 1) 當前視窗的數值卡
info = df_win.iloc[k-1]
c1,c2,c3,c4 = st.columns(4)
def card(container, title, value, sub):
    container.markdown(f"""
    <div style="padding:14px 16px;border-radius:14px;border:1px solid rgba(0,0,0,.08)">
      <div style="font-size:12px;color:#7a8798">{title}</div>
      <div style="font-size:28px;font-weight:700;line-height:1.2">{value}</div>
      <div style="font-size:12px;color:#7a8798;margin-top:4px">{sub}</div>
    </div>
    """, unsafe_allow_html=True)
label = info["label"]
card(c1, "狀態標籤", label, f"{info['t0']:.1f}s – {info['t1']:.1f}s")
card(c2, "緊張/亢奮/平靜", f"{info['stress']:+.2f} / {info['arousal']:+.2f} / {info['calm']:+.2f}", "z-score 組合")
card(c3, "EDA / ACC_std", f"{info['EDA']:.4f} / {info['ACC_std']:.4f}", "視窗平均 / 標準差")
card(c4, "BVP / TEMP", f"{info['BVP']:.4f} / {info['TEMP']:.3f}", "視窗平均")

# 2) 目前尾段內（i0:k）與 QHC 的皮爾森相關
def safe_corr(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.size<3 or b.size<3: return np.nan
    if np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
    return float(np.corrcoef(a, b)[0,1])

seg = slice(i0, k)
corrs = {
    "HR proxy (BVP)": safe_corr(robust_norm(df_win["BVP"].to_numpy()[seg]), y if y.size>0 else np.array([0])),
    "EDA": safe_corr(robust_norm(df_win["EDA"].to_numpy()[seg]), y if y.size>0 else np.array([0])),
    "TEMP": safe_corr(robust_norm(df_win["TEMP"].to_numpy()[seg]), y if y.size>0 else np.array([0])),
    "ACC std": safe_corr(robust_norm(df_win["ACC_std"].to_numpy()[seg]), y if y.size>0 else np.array([0])),
}
st.markdown("#### 📎 目前尾段內的相關（與 QHC）")
colA, colB, colC, colD = st.columns(4)
for (name, r), col in zip(corrs.items(), [colA, colB, colC, colD]):
    col.markdown(f"""
    <div style="padding:12px 14px;border-radius:12px;border:1px solid rgba(0,0,0,.08)">
      <div style="font-size:12px;color:#7a8798">{name}</div>
      <div style="font-size:22px;font-weight:700">{'—' if np.isnan(r) else f'{r:+.2f}'}</div>
      <div style="font-size:12px;color:#7a8798">與 QHC（目前顯示尾段）</div>
    </div>
    """, unsafe_allow_html=True)

# 3) 四個「小圖」（小 multiples）：在同一尾段上看各自波形（各自一張獨立圖,遵循每圖一張）
def small_plot(ts, ys, title):
    fig, ax = plt.subplots(figsize=(12.8, 2.0))
    ax.plot(ts, ys, linewidth=1.4)
    ax.axhline(0, linestyle="--", linewidth=0.8, alpha=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)
    ax.margins(x=0)
    lo, hi = qlim(ys) if ys.size>2 else (-2,2)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Time (s)"); ax.set_ylabel(title)
    st.pyplot(fig, clear_figure=True)

st.markdown("#### 🔎 小圖對照（與主圖同步區間）")
tx = t_mid[seg]
small_plot(tx, robust_norm(df_win["BVP"].to_numpy()[seg]), "HR proxy (BVP, norm)")
small_plot(tx, robust_norm(df_win["EDA"].to_numpy()[seg]), "EDA (norm)")
small_plot(tx, robust_norm(df_win["TEMP"].to_numpy()[seg]), "TEMP (norm)")
small_plot(tx, robust_norm(df_win["ACC_std"].to_numpy()[seg]), "ACC std (norm)")

# ------------- 控制列 & 自動播放 -------------
colL,colM,colR = st.columns([1,1,6])
with colL:
    if st.button("⏮ 上一筆"):
        st.session_state.k = max(1, k-1)
        st.rerun()
with colM:
    if st.button("⏭ 下一筆"):
        st.session_state.k = min(total, k+1)
        st.rerun()
with colR:
    st.write(f"目前：{k}/{total}")

if auto:
    st.session_state.k = k + 1 if k < total else 1
    time.sleep(1.0/float(max(1,speed)))
    st.rerun()
