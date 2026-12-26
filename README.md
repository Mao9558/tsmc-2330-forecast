# 台積電 (2330.TW) 未來 30–180 天股價預測專案

> 本專案已內建 **GitHub Actions 自動排程**：每週一至週五台灣時間 **14:00**（台股收盤後 30 分鐘）自動抓取最新股價並更新下方預測圖表與 CSV。

![台積電 2330.TW 最新預測走勢](tsmc_2330_ml_forecast.png)

## 整合模型說明

1. **XGBoost 機器學習回歸模型**：結合報酬率滯後項、均線乖離（MA5/10/20/60）、RSI(14)、MACD 與滾動波動率進行多步遞迴預測。
2. **Meta Prophet 時間序列模型**：自動偵測趨勢轉折點並拆解週期與季節性。
3. **蒙地卡羅幾何布朗運動（GBM）**：2,000 條隨機路徑模擬 P10 / P50 / P90 區間與期末上漲機率。
4. **Holt 阻尼指數平滑（Damped Trend）**：避免長天期預測線性發散。

## 在 Mac 本機執行

打開「終端機（Terminal）」，依序貼上以下指令：

```bash
cd ~/Desktop/"Ai my life"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 tsmc_2330_ml_forecast.py --days 180 --period 2y
```

執行完成後會在同資料夾產生：
- `tsmc_2330_ml_forecast.png`：雙面板走勢圖（綜合預測區間 + 四模型比較）
- `tsmc_2330_ml_forecast.csv`：每日 P10 / P50 / P90 與各模型預測價格明細

> 若只想先快速看互動網頁，直接雙擊資料夾內的 `tsmc_2330_forecast.html` 即可用瀏覽器開啟。

## 上傳到 GitHub 並啟用每日自動更新

1. 在 GitHub 建立一個新的 Repository（例如 `tsmc-2330-forecast`）。
2. 在 Mac 終端機將資料夾推送上去（將下方網址換成你的 Repo 網址）：
   ```bash
   cd ~/Desktop/"Ai my life"
   git init
   git add .
   git commit -m "feat: 初始化台積電 2330 預測專案與每日排程"
   git branch -M main
   git remote add origin https://github.com/<你的帳號>/tsmc-2330-forecast.git
   git push -u origin main
   ```
3. 到 GitHub Repo 頁面的 **Settings → Actions → General → Workflow permissions**，確認勾選 **Read and write permissions** 並按 Save。
4. 點選上方 **Actions** 分頁 → 選擇 **Daily TSMC 2330 Forecast Update** → 按 **Run workflow** 即可立即測試第一次自動產圖，之後每個交易日 14:00 都會自動更新！

## 免責聲明

本專案僅供程式開發與歷史統計模型學習參考，不構成任何投資建議。
