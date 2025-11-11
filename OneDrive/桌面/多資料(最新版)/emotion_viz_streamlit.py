# -*- coding: utf-8 -*-
# Streamlit 可視化 - 情緒分析（讀整份資料，64 Hz）
# 使用方式：在此檔與 combined_data.csv.xlsx 放同資料夾
#   streamlit run emotion_viz_streamlit.py
#
# 特色：
# 1) 參數化視窗/步長
# 2) 顯示四條感測（BVP/EDA/TEMP/ACC|m|）的時間序列
# 3) 顯示三個指標（緊張度/亢奮/平靜）
# 4) 標籤時間軸（色帶）＋各標籤時間分佈圓餅
# 5) 可匯出每個視窗的結果 CSV

import os
import math
from typing import Iterator, Tuple, Dict
import numpy as np
import pandas as pd
from openpyxl import load_workbook
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="情緒分析可視化", layout="wide")

FS = 64  # 取樣率 (Hz)
DATA_FILENAME = "combined_data.csv.xlsx"

LABELS_ORDER = ["緊張", "興奮/激動", "專注/平穩", "放鬆", "疲勞/低喚醒"]

# ---------- 資料讀取（使用 openpyxl 逐列，避免一次性讀入過大） ----------
def iter_xlsx_rows(path: str) -> Iterator[Tuple[float,float,float,float,float,float]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    header = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    need = ["BVP","EDA","TEMP","ACC X","ACC Y","ACC Z"]
    idx = {h:i for i,h in enumerate(header)}
    if not all(h in idx for h in need):
        st.stop()
    for row in ws.iter_rows(min_row=2, values_only=True):
        vals = [row[idx[h]] for h in need]
        if any(v is None for v in vals):
            continue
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
    df = pd.DataFrame({
        "t": t,
        "BVP": np.array(bvp, float),
        "EDA": np.array(eda, float),
        "TEMP": np.array(temp, float),
        "ACC|m|": accm,
    })
    return df

def baseline_stats(x: np.ndarray, base_n: int) -> tuple[float,float]:
    base = x[:max(1, min(len(x), base_n))]
    mu = float(np.mean(base))
    sd = float(np.std(base))
    if sd <= 1e-9: sd = 1.0
    return mu, sd

def label_rules(zE, zA, zB, zT, stress, arousal, calm) -> str:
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
def compute_windows(df: pd.DataFrame, win_sec: int, step_sec: int) -> pd.DataFrame:
    fs = FS
    win = win_sec * fs
    step = step_sec * fs
    n = df.shape[0]
    if n < win:
        return pd.DataFrame(columns=["t0","t1","label","stress","arousal","calm","EDA","ACC_std","BVP","TEMP"])

    x_bvp = df["BVP"].to_numpy()
    x_eda = df["EDA"].to_numpy()
    x_temp= df["TEMP"].to_numpy()
    x_acc = df["ACC|m|"].to_numpy()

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

        rows.append({
            "t0": start/fs, "t1": end/fs, "label": label,
            "stress": stress, "arousal": arousal, "calm": calm,
            "EDA": eda_mean, "ACC_std": acc_std, "BVP": bvp_mean, "TEMP": temp_mean
        })

    return pd.DataFrame(rows)

# --------------------------- UI ---------------------------
st.title("💗 情緒分析可視化（BVP/EDA/TEMP/ACC）")
st.caption("以 64 Hz 資料，利用 5 秒滑動視窗與簡單規則估計情緒；僅供展示，不做醫療用途。")

folder = os.path.abspath(os.path.dirname(__file__))
data_path = os.path.join(folder, DATA_FILENAME)

exists = os.path.exists(data_path)
if not exists:
    st.error(f"找不到資料檔：{DATA_FILENAME}，請將此檔與資料放同資料夾後再重新整理。")
    st.stop()

left, right = st.columns([1,1])
with left:
    win_sec = st.slider("視窗秒數 (win)", 3, 20, 5, 1)
with right:
    step_sec = st.slider("步長秒數 (step)", 1, 5, 1, 1)

with st.spinner("讀取資料中…"):
    df = load_data(data_path)

st.success(f"已讀取 {df.shape[0]:,} 筆樣本（約 {df.shape[0]/FS:.1f} 秒）。")

with st.spinner("分析計算中…"):
    df_win = compute_windows(df, win_sec, step_sec)

st.write(f"總視窗數：**{df_win.shape[0]:,}**")

# ---------- 圖 1：原始訊號（可下採樣以加速） ----------
ds_every = st.slider("顯示下採樣（每 N 點取 1 點）", 1, 32, 8, 1)
ds = df.iloc[::ds_every, :]

st.subheader("時間序列")
# 單獨繪圖：BVP
fig1, ax1 = plt.subplots()
ax1.plot(ds["t"].to_numpy(), ds["BVP"].to_numpy())
ax1.set_xlabel("Time (s)"); ax1.set_ylabel("BVP")
st.pyplot(fig1, clear_figure=True)

# 單獨繪圖：EDA
fig2, ax2 = plt.subplots()
ax2.plot(ds["t"].to_numpy(), ds["EDA"].to_numpy())
ax2.set_xlabel("Time (s)"); ax2.set_ylabel("EDA")
st.pyplot(fig2, clear_figure=True)

# 單獨繪圖：TEMP
fig3, ax3 = plt.subplots()
ax3.plot(ds["t"].to_numpy(), ds["TEMP"].to_numpy())
ax3.set_xlabel("Time (s)"); ax3.set_ylabel("TEMP")
st.pyplot(fig3, clear_figure=True)

# 單獨繪圖：ACC|m|
fig4, ax4 = plt.subplots()
ax4.plot(ds["t"].to_numpy(), ds["ACC|m|"].to_numpy())
ax4.set_xlabel("Time (s)"); ax4.set_ylabel("ACC |m|")
st.pyplot(fig4, clear_figure=True)

# ---------- 圖 2：三指標（時間序列） ----------
st.subheader("指標（緊張度 / 亢奮 / 平靜）")
fig5, ax5 = plt.subplots()
ax5.plot(df_win["t0"].to_numpy(), df_win["stress"].to_numpy(), label="緊張度")
ax5.plot(df_win["t0"].to_numpy(), df_win["arousal"].to_numpy(), label="亢奮")
ax5.plot(df_win["t0"].to_numpy(), df_win["calm"].to_numpy(), label="平靜")
ax5.set_xlabel("Time (s) (window start)"); ax5.set_ylabel("Score (z-weighted)")
ax5.legend()
st.pyplot(fig5, clear_figure=True)

# ---------- 圖 3：標籤色帶（時間軸） ----------
st.subheader("標籤時間軸")
# 將標籤轉為階梯條帶（用 matplotlib 矩形）
fig6, ax6 = plt.subplots()
y = 1.0
ax6.set_ylim(0, 1)
ax6.set_yticks([])
ax6.set_xlabel("Time (s)")

# 給每種標籤一個整數 id（顏色保持預設循環，不手動指定）
label2id: Dict[str,int] = {lab:i for i,lab in enumerate(LABELS_ORDER)}

for _, r in df_win.iterrows():
    x0, x1 = r["t0"], r["t1"]
    lab = r["label"]
    i = label2id.get(lab, 0)
    # 使用預設色系：不同 id 畫不同線條（這裡簡單用 plot + 粗線條模擬色帶）
    ax6.plot([x0, x1], [0.5, 0.5], linewidth=10 + (i%2)*0.01)  # 避免相同寬度導致覆蓋效果差

st.pyplot(fig6, clear_figure=True)

# ---------- 圖 4：標籤比例圓餅 ----------
st.subheader("標籤比例")
dur = (df_win["t1"] - df_win["t0"]).to_numpy()
labels = df_win["label"].to_numpy()
dur_map: Dict[str,float] = {lab:0.0 for lab in LABELS_ORDER}
for lab, d in zip(labels, dur):
    dur_map[lab] = dur_map.get(lab, 0.0) + float(d)

# 準備資料（只顯示 > 0 的）
pie_labels = []
pie_sizes = []
for lab in LABELS_ORDER:
    if dur_map.get(lab, 0.0) > 0:
        pie_labels.append(lab)
        pie_sizes.append(dur_map[lab])

fig7, ax7 = plt.subplots()
if len(pie_labels) > 0:
    ax7.pie(pie_sizes, labels=pie_labels, autopct='%1.1f%%', startangle=90)
    ax7.axis('equal')
else:
    ax7.text(0.5, 0.5, "沒有可統計的標籤", ha="center", va="center")
st.pyplot(fig7, clear_figure=True)

# ---------- 視窗表格與下載 ----------
st.subheader("視窗結果表")
st.dataframe(df_win.head(200))
csv = df_win.to_csv(index=False).encode("utf-8-sig")
st.download_button("下載視窗結果 CSV", data=csv, file_name="emotion_windows.csv", mime="text/csv")

st.caption("想客製化（例如模型分類、黃金樣板、門檻自動化、或與 BLE 串流），告訴我就改。")


# ---------- 美觀版：總覽圖（像範例一樣的單張總覽） ----------
st.subheader("美觀版：總覽圖（Normalize + QHC 面積）")

smooth_sec = st.slider("平滑秒數（移動平均）", 1, 10, 5, 1)
win_samples = max(1, int(smooth_sec * FS))

# 對原始四軌做簡單平滑與 z-normalize，再放大到 ±100 範圍
def z_norm(x: np.ndarray) -> np.ndarray:
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd <= 1e-9: sd = 1.0
    return (x - mu) / sd

def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1: 
        return x
    k = int(k)
    # 以簡單卷積做平滑
    kernel = np.ones(k, dtype=float) / k
    y = np.convolve(x, kernel, mode="same")
    return y

x_t = df["t"].to_numpy()
bvp_sm  = moving_average(df["BVP"].to_numpy(), win_samples)
eda_sm  = moving_average(df["EDA"].to_numpy(), win_samples)
temp_sm = moving_average(df["TEMP"].to_numpy(), win_samples)
acc_sm  = moving_average(df["ACC|m|"].to_numpy(), win_samples)

bvp_n  = z_norm(bvp_sm)  * 100.0
eda_n  = z_norm(eda_sm)  * 100.0
temp_n = z_norm(temp_sm) * 100.0
acc_n  = z_norm(acc_sm)  * 100.0

# 以視窗結果（calm - stress）作為 QHC，再做 z-normalize 放大到 ±100
if not df_win.empty:
    t_mid = 0.5 * (df_win["t0"].to_numpy() + df_win["t1"].to_numpy())
    qhc_raw = (df_win["calm"].to_numpy() - df_win["stress"].to_numpy())
    qhc_n = z_norm(qhc_raw) * 100.0

    # 內插到秒級時間軸上
    from numpy import interp
    qhc_on_t = interp(x_t, t_mid, qhc_n, left=qhc_n[0], right=qhc_n[-1])
else:
    qhc_on_t = np.zeros_like(x_t)

fig_ov, ax_ov = plt.subplots(figsize=(12, 3.5))

# 四條「儀表」線（用虛線、適中線寬；不設定顏色，遵循預設配色）
ax_ov.plot(x_t, bvp_n,  linestyle="--", linewidth=1.2, label="HR (norm)")   # 以 BVP 代表
ax_ov.plot(x_t, eda_n,  linestyle="--", linewidth=1.2, label="EDA (norm)")
ax_ov.plot(x_t, temp_n, linestyle="--", linewidth=1.2, label="TEMP (norm)")
ax_ov.plot(x_t, acc_n,  linestyle="--", linewidth=1.2, label="ACC (norm)")

# 粗實線 + 面積：QHC
ax_ov.plot(x_t, qhc_on_t, linewidth=2.5, label="QHC")
ax_ov.fill_between(x_t, 0.0, qhc_on_t, alpha=0.15)  # 不設定色碼，沿用預設配色的 alpha

# 基準虛線（0）
ax_ov.axhline(0.0, linestyle="--", linewidth=1.0, alpha=0.6)

# 風格：去掉右/上框線、微調刻度與邊距
ax_ov.spines["top"].set_visible(False)
ax_ov.spines["right"].set_visible(False)
ax_ov.set_xlabel("Time (s)")
ax_ov.set_ylabel("Normalized (HR/EDA/TEMP/ACC)；QHC 尺度")
ax_ov.margins(x=0)

ax_ov.legend(loc="upper right")
st.pyplot(fig_ov, clear_figure=True)


# ========================= QHC 風格美化（高質感版） =========================
st.subheader("🎨 QHC 風格美化（高質感版）")

with st.expander("外觀設定（建議先用預設）", expanded=True):
    smooth_ma = st.slider("平滑：移動平均秒數", 1, 10, 4, 1)
    smooth_ema = st.slider("平滑：指數平滑秒數", 0, 10, 3, 1)
    clip_pct = st.slider("離群裁切（百分位；越小越平滑）", 90, 100, 99, 1)
    ds_plot = st.slider("顯示下採樣（每 N 點取 1）", 1, 64, 16, 1)

# Robust normalize（MAD）
def robust_norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(float)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * (mad if mad > 1e-9 else np.std(x) if np.std(x) > 1e-9 else 1.0)
    return (x - med) / scale

def moving_average_series(x: np.ndarray, sec: int, fs: int) -> np.ndarray:
    k = max(1, int(sec * fs))
    if k <= 1: return x
    kernel = np.ones(k) / k
    return np.convolve(x, kernel, mode="same")

def ema_series(x: np.ndarray, sec: int, fs: int) -> np.ndarray:
    n = max(1, int(sec * fs))
    if n <= 1: return x
    alpha = 2.0 / (n + 1.0)
    y = np.zeros_like(x, dtype=float)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y

def clip_percentile(x: np.ndarray, p: float) -> np.ndarray:
    lo = np.percentile(x, 100 - p)
    hi = np.percentile(x, p)
    return np.clip(x, lo, hi)

def qhc_theme_plot():
    t = df["t"].to_numpy()
    BVP = df["BVP"].to_numpy()
    EDA = df["EDA"].to_numpy()
    TEMP= df["TEMP"].to_numpy()
    ACCm= df["ACC|m|"].to_numpy()

    # 去除極端值（只影響顯示，不影響計算）
    BVP = clip_percentile(BVP, clip_pct)
    EDA = clip_percentile(EDA, clip_pct)
    TEMP= clip_percentile(TEMP, clip_pct)
    ACCm= clip_percentile(ACCm, clip_pct)

    # 平滑
    BVP = moving_average_series(BVP, smooth_ma, FS)
    EDA = moving_average_series(EDA, smooth_ma, FS)
    TEMP= moving_average_series(TEMP, smooth_ma, FS)
    ACCm= moving_average_series(ACCm, smooth_ma, FS)

    BVP = ema_series(BVP, smooth_ema, FS)
    EDA = ema_series(EDA, smooth_ema, FS)
    TEMP= ema_series(TEMP, smooth_ema, FS)
    ACCm= ema_series(ACCm, smooth_ema, FS)

    # robust normalize -> 放大至 ±100
    BVPn  = robust_norm(BVP)  * 100.0
    EDAn  = robust_norm(EDA)  * 100.0
    TEMPn = robust_norm(TEMP) * 100.0
    ACCmn = robust_norm(ACCm) * 100.0

    # QHC 以 (calm - stress) 內插至樣本級
    if not df_win.empty:
        t_mid = 0.5 * (df_win["t0"].to_numpy() + df_win["t1"].to_numpy())
        qhc_raw = (df_win["calm"].to_numpy() - df_win["stress"].to_numpy())
        from numpy import interp
        QHCn = robust_norm(qhc_raw) * 100.0
        QHC  = interp(t, t_mid, QHCn, left=QHCn[0], right=QHCn[-1])
    else:
        QHC = np.zeros_like(t)

    # 下採樣顯示
    t = t[::ds_plot]
    BVPn = BVPn[::ds_plot]
    EDAn = EDAn[::ds_plot]
    TEMPn= TEMPn[::ds_plot]
    ACCmn= ACCmn[::ds_plot]
    QHC  = QHC[::ds_plot]

    # 色彩：使用與你截圖相近的風格
    color_qhc = "#e91e63"  # 粉紅
    color_acc = "#7f8c8d"  # 灰
    color_temp= "#2ecc71"  # 綠
    color_eda = "#f39c12"  # 橘
    color_bvp = "#3498db"  # 藍

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 3.8))

    ax.plot(t, BVPn,  linestyle="--", linewidth=1.2, color=color_bvp,  label="HR (norm)")
    ax.plot(t, EDAn,  linestyle="--", linewidth=1.2, color=color_eda,  label="EDA (norm)")
    ax.plot(t, TEMPn, linestyle="--", linewidth=1.2, color=color_temp, label="TEMP (norm)")
    ax.plot(t, ACCmn, linestyle=(0,(4,4)), linewidth=1.2, color=color_acc, label="ACC (norm)")

    ax.plot(t, QHC, linewidth=2.8, color=color_qhc, label="QHC")
    ax.fill_between(t, 0.0, QHC, color=color_qhc, alpha=0.18)

    ax.axhline(0.0, linestyle="--", linewidth=1.0, color="#95a5a6")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized（HR/EDA/TEMP/ACC）；QHC 尺度")
    ax.margins(x=0)
    ax.legend(loc="upper right", ncol=5, frameon=False)
    st.pyplot(fig, clear_figure=True)

qhc_theme_plot()
