#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Emotion analyzer (terminal only) for BVP/EDA/TEMP/ACC (64 Hz)
------------------------------------------------------------
Usage:
  python emotion_terminal.py --file combined_data.csv.xlsx --win 5 --step 1 --max None

- --file : path to your XLSX (headers must include BVP, EDA, TEMP, ACC X, ACC Y, ACC Z)
- --win  : window size in seconds (default 5)
- --step : step size in seconds (default 1)
- --max  : limit number of samples for quick preview (e.g., 20000). None = full file.

Output:
  Lines like:
  [    0.0s–    5.0s] 標籤=緊張 | 緊張度=+1.45 亢奮=+1.12 平靜=-0.32 | EDA=... ACC_std=... BVP=... TEMP=...

Notes:
- Baseline for z-scores uses the first 60 seconds.
- Labels are rule-based and meant for quick demo, not medical use.
"""

import argparse
import math
from typing import List, Tuple
import numpy as np
from openpyxl import load_workbook

FS = 64  # Hz

def iter_data_xlsx(path: str, max_rows: int | None = None):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    needed = ["BVP","EDA","TEMP","ACC X","ACC Y","ACC Z"]
    idx = {h:i for i,h in enumerate(headers)}
    if not all(h in idx for h in needed):
        raise ValueError(f"XLSX must contain columns: {needed}. Found: {headers}")
    count = 0
    for row in ws.iter_rows(min_row=2, values_only=True):
        vals = [row[idx[h]] for h in needed]
        if any(v is None for v in vals):
            continue
        yield tuple(float(v) for v in vals)
        count += 1
        if max_rows is not None and count >= max_rows:
            break

def baseline_stats(x: np.ndarray, base_n: int) -> tuple[float,float]:
    base = x[:max(1, min(len(x), base_n))]
    mu = float(np.mean(base))
    sd = float(np.std(base))
    if sd <= 1e-9: sd = 1.0
    return mu, sd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="combined_data.csv.xlsx")
    ap.add_argument("--win", type=int, default=5)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--max", type=str, default=None, help="max samples for preview; e.g., 20000 or None")
    args = ap.parse_args()

    max_samples = None if (args.max is None or args.max.lower()=="none") else int(args.max)

    # Stream into arrays (you can flip to true streaming later if needed)
    bvp, eda, temp, accx, accy, accz = [], [], [], [], [], []
    for BVP, EDA, TEMP, AX, AY, AZ in iter_data_xlsx(args.file, max_samples):
        bvp.append(BVP); eda.append(EDA); temp.append(TEMP)
        accx.append(AX);  accy.append(AY); accz.append(AZ)

    n = len(bvp)
    if n < args.win * FS:
        print("資料太短，無法建立至少一個視窗。")
        return

    bvp = np.asarray(bvp, float)
    eda = np.asarray(eda, float)
    temp = np.asarray(temp, float)
    acc_mag = np.sqrt(np.square(accx) + np.square(accy) + np.square(accz))

    base_n = min(n, 60*FS)
    mu_eda, sd_eda = baseline_stats(eda, base_n)
    mu_bvp, sd_bvp = baseline_stats(bvp, base_n)
    mu_temp, sd_temp = baseline_stats(temp, base_n)
    acc_sd_base = float(np.std(acc_mag[:base_n] if base_n>1 else acc_mag))

    win = int(args.win*FS)
    step = int(args.step*FS)

    # Print header
    print(f"# 檔案: {args.file}")
    print(f"# 取樣率: {FS} Hz | 視窗: {args.win}s | 步長: {args.step}s | 總樣本: {n}")
    print("# 欄位：標籤、緊張度(Stress)、亢奮(Arousal)、平靜(Calm)，以及各感測平均/變異")
    print("--------------------------------------------------------------------------------------------------------------------------------")

    for start in range(0, n - win + 1, step):
        end = start + win
        eda_mean = float(np.mean(eda[start:end]))
        acc_std  = float(np.std(acc_mag[start:end]))
        bvp_mean = float(np.mean(bvp[start:end]))
        temp_mean= float(np.mean(temp[start:end]))

        zE = (eda_mean - mu_eda) / sd_eda
        zA = (acc_std - acc_sd_base) / (acc_sd_base if acc_sd_base>1e-9 else 1.0)
        zB = (bvp_mean - mu_bvp) / sd_bvp
        zT = (temp_mean - mu_temp) / sd_temp

        stress = 1.0*zE + 0.6*zB + 0.5*zA - 0.3*zT
        arousal= 0.7*zA + 0.6*zB + 0.6*zE
        calm   = -0.8*zA - 0.6*zE + 0.2*zT

        if stress > 1.2:
            label = "緊張"
        elif arousal > 1.0 and zA > 0.5:
            label = "興奮/激動"
        elif calm > 0.8 and zA < -0.3 and zE < 0.0:
            label = "放鬆"
        elif (zB < -0.6 and zT < -0.3) or (calm > 0.3 and zB < -0.3):
            label = "疲勞/低喚醒"
        else:
            label = "專注/平穩"

        t0 = start / FS; t1 = end / FS
        print(f"[{t0:7.1f}s–{t1:7.1f}s] 標籤={label:<6} | 緊張度={stress:+5.2f} 亢奮={arousal:+5.2f} 平靜={calm:+5.2f} | "
              f"EDA={eda_mean:7.4f}  ACC_std={acc_std:7.4f}  BVP={bvp_mean:8.4f}  TEMP={temp_mean:7.3f}")

if __name__ == "__main__":
    main()
