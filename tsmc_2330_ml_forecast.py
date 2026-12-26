"""
台積電 (2330.TW) 進階機器學習與量化預測腳本（未來 30–180 天）
==============================================================
整合四種預測模型 + 綜合平均（Ensemble）：
  1. XGBoost 機器學習回歸模型（技術指標 + 滯後特徵滾動預測）
  2. Meta Prophet 時間序列模型（趨勢轉折點 + 季節性分解）
  3. 蒙地卡羅幾何布朗運動（Monte Carlo GBM，2,000 條隨機路徑）
  4. Holt 阻尼指數平滑（Damped Trend）

適用環境：MacBook Air (Apple Silicon M1–M5) / Windows / GitHub Actions
安裝套件：
  pip3 install -r requirements.txt
  （或 pip3 install yfinance pandas numpy matplotlib scikit-learn xgboost prophet）

執行範例：
  python3 tsmc_2330_ml_forecast.py --days 180 --period 2y

免責聲明：
  本程式僅供程式開發與歷史統計模型研究參考，不構成任何投資建議。
"""

import argparse
import warnings
from datetime import timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def fetch_tsmc_ohlcv(ticker: str = "2330.TW", period: str = "2y") -> pd.DataFrame:
    """從 Yahoo Finance 下載台積電歷史日線 OHLCV 資料。"""
    import yfinance as yf

    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError(f"無法下載 {ticker} 資料，請檢查網路連線或股票代號。")

    # 兼容 yfinance 新版 MultiIndex 欄位格式
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def build_features(close_series: pd.Series) -> pd.DataFrame:
    """建立 XGBoost 所需的技術指標與時間序列滯後特徵。"""
    s = close_series.astype(float)
    df = pd.DataFrame({"close": s})
    df["ret_1d"] = s.pct_change(1)
    df["ret_5d"] = s.pct_change(5)
    df["ret_10d"] = s.pct_change(10)
    df["ret_20d"] = s.pct_change(20)

    for w in [5, 10, 20, 60]:
        ma = s.rolling(w).mean()
        df[f"ma_ratio_{w}"] = s / ma - 1.0

    df["vol_10d"] = df["ret_1d"].rolling(10).std()
    df["vol_20d"] = df["ret_1d"].rolling(20).std()

    # RSI(14)
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    # MACD
    ema12 = s.ewm(span=12, adjust=False).mean()
    ema26 = s.ewm(span=26, adjust=False).mean()
    df["macd_norm"] = (ema12 - ema26) / s

    # 日曆循環特徵
    df["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 5.0)
    df["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 5.0)
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12.0)

    # 預測目標：下一交易日對數報酬率
    df["target_log_ret"] = np.log(s.shift(-1) / s)
    return df


def run_xgboost_forecast(close: pd.Series, future_dates: pd.DatetimeIndex, seed: int = 42):
    """訓練 XGBoost 並滾動遞迴預測未來每個交易日的收盤價與區間。"""
    try:
        from xgboost import XGBRegressor
    except ImportError:
        print("[提示] 未安裝 xgboost，略過 XGBoost 模型（可執行 pip3 install xgboost 安裝）。")
        return None

    feat_df = build_features(close).dropna()
    feature_cols = [c for c in feat_df.columns if c not in ("close", "target_log_ret")]

    X = feat_df[feature_cols].values
    y = feat_df["target_log_ret"].values

    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X, y)

    # 用訓練殘差估算單日預測誤差標準差
    preds_in = model.predict(X)
    resid_std = float(np.std(y - preds_in))
    daily_vol = float(np.log(close / close.shift(1)).dropna().std())
    step_sigma = max(resid_std, daily_vol * 0.85)

    # 滾動遞迴預測（加入輕微阻尼避免長期誤差累積發散）
    history = close.copy()
    p50_list, p10_list, p90_list = [], [], []

    for step_idx, dt in enumerate(future_dates, start=1):
        latest_feat = build_features(history)[feature_cols].iloc[[-1]].fillna(0.0).values
        pred_lr = float(model.predict(latest_feat)[0])
        # 限制單日極端預測值並隨步長微幅收斂至歷史均報酬
        pred_lr = float(np.clip(pred_lr, -0.035, 0.035)) * (0.992 ** step_idx)
        next_price = float(history.iloc[-1]) * np.exp(pred_lr)

        history.loc[dt] = next_price
        band = 1.2816 * step_sigma * np.sqrt(step_idx)
        p50_list.append(next_price)
        p10_list.append(next_price * np.exp(-band))
        p90_list.append(next_price * np.exp(band))

    return {
        "p10": np.array(p10_list),
        "p50": np.array(p50_list),
        "p90": np.array(p90_list),
    }


def run_prophet_forecast(close: pd.Series, future_dates: pd.DatetimeIndex):
    """使用 Meta Prophet 進行趨勢與季節性時間序列預測。"""
    try:
        from prophet import Prophet
    except ImportError:
        print("[提示] 未安裝 prophet，略過 Prophet 模型（可執行 pip3 install prophet 安裝）。")
        return None

    train_df = pd.DataFrame({"ds": close.index, "y": np.log(close.values)})
    m = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05,
        interval_width=0.80,
    )
    m.fit(train_df)

    future_df = pd.DataFrame({"ds": future_dates})
    fc = m.predict(future_df)

    # 對齊起始價位，避免最後一日與首日預測出現跳空落差
    last_log = np.log(float(close.iloc[-1]))
    last_fit = float(m.predict(pd.DataFrame({"ds": [close.index[-1]]}))["yhat"].iloc[0])
    shift = last_log - last_fit

    return {
        "p10": np.exp(fc["yhat_lower"].values + shift),
        "p50": np.exp(fc["yhat"].values + shift),
        "p90": np.exp(fc["yhat_upper"].values + shift),
    }


def run_gbm_and_holt(close: pd.Series, n_steps: int, n_sims: int = 2000, seed: int = 42):
    """執行蒙地卡羅 GBM 與 Holt 阻尼指數平滑預測。"""
    rng = np.random.default_rng(seed)
    log_ret = np.log(close / close.shift(1)).dropna()
    mu_daily = float(log_ret.mean())
    sigma_daily = float(log_ret.std())
    ann_vol = sigma_daily * np.sqrt(252)
    s0 = float(close.iloc[-1])

    # 1) Monte Carlo GBM
    drift = mu_daily - 0.5 * (sigma_daily ** 2)
    shocks = rng.normal(0.0, 1.0, size=(n_steps, n_sims))
    paths = np.zeros((n_steps + 1, n_sims))
    paths[0] = s0
    for t in range(1, n_steps + 1):
        paths[t] = paths[t - 1] * np.exp(drift + sigma_daily * shocks[t - 1])

    gbm = {
        "p10": np.percentile(paths[1:], 10, axis=1),
        "p50": np.percentile(paths[1:], 50, axis=1),
        "p90": np.percentile(paths[1:], 90, axis=1),
    }
    prob_up = float((paths[-1] > s0).mean())

    # 2) Damped Holt Trend
    log_p = np.log(close.values)
    alpha, beta, phi = 0.30, 0.10, 0.96
    level = float(log_p[0])
    trend = 0.0
    for y in log_p[1:]:
        prev = level
        level = alpha * float(y) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend

    steps = np.arange(1, n_steps + 1)
    log_holt = np.log(s0) + np.cumsum(phi ** steps) * trend
    sd_steps = sigma_daily * np.sqrt(steps)
    holt = {
        "p10": np.exp(log_holt - 1.2816 * sd_steps),
        "p50": np.exp(log_holt),
        "p90": np.exp(log_holt + 1.2816 * sd_steps),
    }

    return gbm, holt, ann_vol, prob_up


def plot_results(close: pd.Series, df: pd.DataFrame, active_models: list, ticker: str, out_png: str):
    """繪製雙面板預測走勢圖（上方：綜合預測區間；下方：四模型比較）。"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [1.35, 1]})

    # 僅繪製近 180 個交易日歷史價讓圖表更清晰
    hist_plot = close.tail(180)

    # Panel 1: Ensemble
    ax1.plot(hist_plot.index, hist_plot.values, label=f"{ticker} Historical Close", color="#0f172a", lw=2.2)
    ax1.plot(df["Date"], df["Ensemble_P50"], label="Ensemble Median (P50)", color="#0284c7", ls="--", lw=2.4)
    ax1.fill_between(df["Date"], df["Ensemble_P10"], df["Ensemble_P90"], color="#38bdf8", alpha=0.22, label="80% Band (P10 - P90)")
    ax1.set_title(f"{ticker} {df['CalendarDay'].iloc[-1]}-Day ML + Quant Forecast ({' / '.join(active_models)})", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Price (TWD)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left")

    # Panel 2: Model Comparison
    ax2.plot(hist_plot.index[-40:], hist_plot.values[-40:], color="#64748b", lw=1.6, label="Recent History")
    palette = {
        "XGBoost": ("#f97316", "-"),
        "Prophet": ("#8b5cf6", "-"),
        "GBM": ("#0ea5e9", "--"),
        "Holt": ("#10b981", "-."),
    }
    for name in active_models:
        col = f"{name}_P50"
        if col in df.columns:
            color, ls = palette.get(name, ("#334155", "-"))
            ax2.plot(df["Date"], df[col], label=f"{name} (P50)", color=color, ls=ls, lw=2.0)

    ax2.set_title("Model-by-Model Median Trajectory Comparison", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Price (TWD)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", ncol=3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="台積電 (2330.TW) 機器學習 + 量化 30–180 天走勢預測")
    parser.add_argument("--ticker", type=str, default="2330.TW", help="Yahoo Finance 股票代號")
    parser.add_argument("--period", type=str, default="2y", help="歷史訓練資料區間 (1y, 2y, 3y)")
    parser.add_argument("--days", type=int, default=180, help="預測日曆天數 (30–180)")
    parser.add_argument("--sims", type=int, default=2000, help="蒙地卡羅模擬次數")
    parser.add_argument("--out-csv", type=str, default="tsmc_2330_ml_forecast.csv", help="輸出 CSV 檔名")
    parser.add_argument("--out-png", type=str, default="tsmc_2330_ml_forecast.png", help="輸出圖表檔名")
    args = parser.parse_args()

    days = max(30, min(180, args.days))
    print(f"正在下載 {args.ticker} 近 {args.period} 歷史資料...")
    ohlcv = fetch_tsmc_ohlcv(args.ticker, period=args.period)
    close = ohlcv["Close"]

    n_steps = max(5, int(round(days * 252 / 365)))
    future_dates = pd.bdate_range(close.index[-1] + timedelta(days=1), periods=n_steps)
    cal_days = np.round(np.arange(1, n_steps + 1) * 365 / 252).astype(int)

    print("正在執行蒙地卡羅 GBM 與 Holt 阻尼趨勢模型...")
    gbm, holt, ann_vol, prob_up = run_gbm_and_holt(close, n_steps, n_sims=args.sims)

    print("正在訓練 XGBoost 機器學習模型...")
    xgb = run_xgboost_forecast(close, future_dates)

    print("正在訓練 Meta Prophet 時間序列模型...")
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

    out_df = pd.DataFrame({
        "Date": future_dates,
        "CalendarDay": cal_days,
        "Ensemble_P10": ens_p10,
        "Ensemble_P50": ens_p50,
        "Ensemble_P90": ens_p90,
    })
    for name, res in model_dict.items():
        out_df[f"{name}_P50"] = res["p50"]

    out_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    plot_results(close, out_df, active_models, args.ticker, args.out_png)

    last_price = float(close.iloc[-1])
    print("\n" + "=" * 82)
    print(f"標的：{args.ticker} | 最新收盤：NT${last_price:,.1f} ({close.index[-1].strftime('%Y-%m-%d')})")
    print(f"啟用模型：{', '.join(active_models)} | 年化波動率：{ann_vol:.1%} | GBM 期末上漲機率：{prob_up:.1%}")
    print("-" * 82)
    for target_day in [30, 60, 90, 120, 180]:
        if target_day <= days:
            idx = (out_df["CalendarDay"] - target_day).abs().idxmin()
            row = out_df.loc[idx]
            ret = (row["Ensemble_P50"] - last_price) / last_price
            print(
                f"第 {target_day:3d} 天 ({row['Date'].strftime('%Y-%m-%d')}): "
                f"P10 = NT${row['Ensemble_P10']:,.0f} | "
                f"綜合 P50 = NT${row['Ensemble_P50']:,.0f} ({ret:+.1%}) | "
                f"P90 = NT${row['Ensemble_P90']:,.0f}"
            )
    print("=" * 82)
    print(f"已輸出圖表：{args.out_png}")
    print(f"已輸出數據：{args.out_csv}")


if __name__ == "__main__":
    main()
