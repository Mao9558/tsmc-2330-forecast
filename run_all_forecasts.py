"""
台股 6 檔核心標的（2330 / 0050 / 00918 / 00631L / 00685L / 2454）
批次機器學習 + 量化預測腳本（未來 30–180 天）
================================================================
會依序抓取 6 檔最新歷史股價，執行四模型（GBM / Holt / XGBoost / Prophet）與綜合平均，
輸出各檔專屬 PNG 圖表與 CSV 至 forecasts/ 資料夾，並自動更新 README.md 總覽表。
"""

import argparse
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

from tsmc_2330_ml_forecast import (
    fetch_tsmc_ohlcv,
    run_gbm_and_holt,
    run_xgboost_forecast,
    run_prophet_forecast,
    plot_results,
)

TARGETS = [
    ("2330.TW", "2330", "台積電"),
    ("0050.TW", "0050", "元大台灣50"),
    ("00918.TW", "00918", "大華優利高填息30"),
    ("00631L.TW", "00631L", "元大台灣50正2"),
    ("00685L.TW", "00685L", "群益臺灣加權正2"),
    ("2454.TW", "2454", "聯發科"),
]


def run_single_target(ticker: str, code: str, name: str, days: int, period: str, sims: int, out_dir: str):
    """對單一標的執行四模型預測並輸出 PNG 與 CSV。"""
    print(f"\n>>> 正在處理 {code} {name} ({ticker}) ...")
    ohlcv = fetch_tsmc_ohlcv(ticker, period=period)
    close = ohlcv["Close"]

    n_steps = max(5, int(round(days * 252 / 365)))
    future_dates = pd.bdate_range(close.index[-1] + timedelta(days=1), periods=n_steps)
    cal_days = np.round(np.arange(1, n_steps + 1) * 365 / 252).astype(int)

    gbm, holt, ann_vol, prob_up = run_gbm_and_holt(close, n_steps, n_sims=sims)
    xgb = run_xgboost_forecast(close, future_dates)
    prophet = run_prophet_forecast(close, future_dates)

    model_dict = {"GBM": gbm, "Holt": holt}
    if xgb is not None:
        model_dict["XGBoost"] = xgb
    if prophet is not None:
        model_dict["Prophet"] = prophet

    active_models = list(model_dict.keys())
    ens_p10 = np.mean([m["p10"] for m in model_dict.values()], axis=0)
    ens_p50 = np.mean([m["p50"] for m in model_dict.values()], axis=0)
    ens_p90 = np.mean([m["p90"] for m in model_dict.values()], axis=0)

    out_df = pd.DataFrame(
        {
            "Date": future_dates,
            "CalendarDay": cal_days,
            "Ensemble_P10": ens_p10,
            "Ensemble_P50": ens_p50,
            "Ensemble_P90": ens_p90,
        }
    )
    for m_name, res in model_dict.items():
        out_df[f"{m_name}_P50"] = res["p50"]

    csv_path = os.path.join(out_dir, f"{code}_forecast.csv")
    png_path = os.path.join(out_dir, f"{code}_forecast.png")
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    plot_results(close, out_df, active_models, f"{code} ({ticker})", png_path)

    # 同步保留原本根目錄的台積電圖表與 CSV
    if code == "2330":
        shutil.copyfile(png_path, "tsmc_2330_ml_forecast.png")
        shutil.copyfile(csv_path, "tsmc_2330_ml_forecast.csv")

    last_price = float(close.iloc[-1])
    last_date = close.index[-1].strftime("%Y-%m-%d")

    def pick_day(target_d: int):
        idx = (out_df["CalendarDay"] - target_d).abs().idxmin()
        row = out_df.loc[idx]
        p50 = float(row["Ensemble_P50"])
        p10 = float(row["Ensemble_P10"])
        p90 = float(row["Ensemble_P90"])
        ret = (p50 - last_price) / last_price
        return p10, p50, p90, ret

    d30 = pick_day(30)
    d90 = pick_day(90)
    d180 = pick_day(min(180, days))

    print(
        f"    完成 {code} {name} | 收盤: NT${last_price:,.2f} ({last_date}) | "
        f"30天 P50: NT${d30[1]:,.1f} ({d30[3]:+.1%}) | "
        f"90天 P50: NT${d90[1]:,.1f} ({d90[3]:+.1%}) | "
        f"180天 P50: NT${d180[1]:,.1f} ({d180[3]:+.1%})"
    )

    return {
        "代號": code,
        "名稱": name,
        "基準日": last_date,
        "最新收盤": round(last_price, 2),
        "30天_P50": round(d30[1], 2),
        "30天報酬%": round(d30[3] * 100, 1),
        "90天_P50": round(d90[1], 2),
        "90天報酬%": round(d90[3] * 100, 1),
        "180天_P10": round(d180[0], 2),
        "180天_P50": round(d180[1], 2),
        "180天_P90": round(d180[2], 2),
        "180天報酬%": round(d180[3] * 100, 1),
        "年化波動率%": round(ann_vol * 100, 1),
        "GBM上漲機率%": round(prob_up * 100, 1),
    }


def update_readme_summary(rows: list):
    """將最新 6 檔預測摘要表自動寫入 README.md 的標記區塊。"""
    readme_path = "README.md"
    if not os.path.exists(readme_path):
        return

    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()

    tw_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    lines = [
        f"_最後更新時間：{tw_now}（台灣時間）_\n",
        "| 代號 | 名稱 | 最新收盤 | 30天 P50 | 90天 P50 | 180天 P50 (區間 P10–P90) | 年化波動率 | GBM 上漲機率 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        fmt = lambda v: f"{v:,.0f}" if v >= 500 else f"{v:,.2f}"
        lines.append(
            f"| **{r['代號']}** | {r['名稱']} | {fmt(r['最新收盤'])} | "
            f"{fmt(r['30天_P50'])} ({r['30天報酬%']:+.1f}%) | "
            f"{fmt(r['90天_P50'])} ({r['90天報酬%']:+.1f}%) | "
            f"**{fmt(r['180天_P50'])}** ({r['180天報酬%']:+.1f}%)<br>{fmt(r['180天_P10'])}–{fmt(r['180天_P90'])} | "
            f"{r['年化波動率%']:.1f}% | {r['GBM上漲機率%']:.1f}% |"
        )
    table_md = "\n".join(lines)

    pattern = r"(<!-- FORECAST_SUMMARY_START -->).*?(<!-- FORECAST_SUMMARY_END -->)"
    replacement = f"\\1\n{table_md}\n\\2"
    new_content, count = re.subn(pattern, replacement, content, flags=re.DOTALL)
    if count > 0:
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(new_content)
        print("\n已自動更新 README.md 總覽表。")


def main():
    parser = argparse.ArgumentParser(description="批次執行台股 6 檔 30–180 天機器學習與量化預測")
    parser.add_argument("--days", type=int, default=180, help="預測日曆天數 (30–180)")
    parser.add_argument("--period", type=str, default="2y", help="歷史訓練資料區間 (1y, 2y, 3y)")
    parser.add_argument("--sims", type=int, default=2000, help="蒙地卡羅模擬次數")
    args = parser.parse_args()

    out_dir = "forecasts"
    os.makedirs(out_dir, exist_ok=True)
    days = max(30, min(180, args.days))

    summary_rows = []
    for ticker, code, name in TARGETS:
        row = run_single_target(ticker, code, name, days, args.period, args.sims, out_dir)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "summary.csv"), index=False, encoding="utf-8-sig")
    update_readme_summary(summary_rows)
    print("\n=== 全部 6 檔預測完成！結果已存於 forecasts/ 資料夾 ===")


if __name__ == "__main__":
    main()
