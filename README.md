# AIoT HW3 - Car Price Prediction with Multiple Linear Regression

> 學號：4112056007  
> 課程：AIoT 智慧物聯網  
> 作業：HW3 多元線性回歸分析  

---

## 📌 資料集來源

- **資料集名稱**：Car Price Prediction  
- **來源**：Kaggle  
- **連結**：https://www.kaggle.com/datasets/hellbuoy/car-price-prediction  
- **特徵數**：26 個原始欄位，前處理後使用 10 個選定特徵  
- **樣本數**：205 筆  

---

## 🎯 分析目標

使用 CRISP-DM 流程，對汽車價格資料集進行完整的多元線性回歸分析，比較 Simple LR、Multiple LR、Ridge Regression 三種模型，並選定最佳模型進行預測與評估。

---

## 📁 檔案結構

```
AIoT_HW3/
├── 4112056007_hw2.ipynb         # 主程式（含完整 CRISP-DM 流程）
├── EDA.py                       # 探索性資料分析腳本
├── generate_report.py           # 報告生成輔助腳本
├── CarPrice_Assignment.csv      # 原始資料集
├── processed_carprice.csv       # 前處理後資料
├── 對話紀錄.pdf                  # GPT 對話紀錄（pdfCrowd 匯出）
├── README.md                    # 本說明文件
└── figures/
    ├── eda/
    │   ├── correlation_heatmap.png
    │   ├── numerical_histograms.png
    │   └── price_distribution.png
    ├── feature_selection/
    │   └── feature_importance.png
    └── modeling/
        ├── predicted_vs_actual.png
        ├── residual_plot.png
        ├── qq_plot_residuals.png
        └── confidence_prediction_interval.png
```

---

## 🔄 CRISP-DM 流程

### 1. Business Understanding
預測二手車價格，協助消費者與業者進行合理定價判斷。

### 2. Data Understanding
- 原始資料 205 筆、26 個欄位（含類別型與數值型特徵）
- 無缺失值
- 目標變數 `price` 呈右偏分布（適合 log 轉換）

主要 EDA 發現：
- `enginesize`、`curbweight`、`horsepower` 與 price 相關性最高（r > 0.8）
- 品牌（BMW、Porsche）對價格有顯著影響

### 3. Data Preparation
| 步驟 | 說明 |
|---|---|
| 品牌擷取 | 從 CarName 取第一個單字作為品牌，修正拼字錯誤 |
| 文字轉數值 | `doornumber`、`cylindernumber` 轉為整數 |
| Log 轉換 | 對 `price` 取 log，改善右偏分布 |
| One-Hot Encoding | 對類別型特徵進行編碼（前處理後 60 欄）|
| 特徵選擇 | 以 RFE + 相關性分析選定 10 個最重要特徵 |

**最終選定特徵：**
`enginesize`, `horsepower`, `curbweight`, `carwidth`, `wheelbase`, `citympg`, `boreratio`, `drivewheel_rwd`, `brand_bmw`, `brand_porsche`

### 4. Modeling

| 模型 | Train R² | Test R² | Test RMSE | Test MAE |
|---|---|---|---|---|
| Simple Linear Regression | 0.4124 | 0.5236 | 6132 | 3252 |
| **Multiple Linear Regression ✅** | **0.8521** | **0.9387** | **2200** | **1526** |
| Ridge Regression | 0.8538 | 0.9400 | 2176 | 1512 |

### 5. Evaluation

**最終選擇：Multiple Linear Regression**

選擇理由：
- Ridge 與 Multiple LR 的 Test R² 差距僅 0.0013，RMSE 差距僅 23 元，無顯著改善
- OLS 殘差診斷通過所有假設：
  - Shapiro-Wilk p-value = **0.249 > 0.05**（殘差符合常態分布）✅
  - Durbin-Watson = **2.057**（無自相關）✅
- Multiple LR 係數可解釋性更高，適合業務應用

### 6. Deployment

模型以 `sklearn Pipeline` 封裝（StandardScaler + LinearRegression），可透過以下方式部署：
```python
# 載入模型進行預測
y_pred_log = model.predict(X_new)
y_pred_price = np.exp(y_pred_log)  # 還原實際價格
```

---

## 📊 主要結果圖表

### Predicted vs Actual
預測值與實際值接近對角線，模型擬合良好。

### Confidence & Prediction Interval
以 Horsepower 為例，展示 95% 信賴區間與預測區間。

### Residual Q-Q Plot
殘差接近常態分布，線性回歸假設成立。

---

## 🤖 AI 協助說明

- **GPT 輔助內容**：協助進行程式碼架構設計、模型選擇建議與報告撰寫（詳見 `對話紀錄.pdf`）
- **NotebookLM 摘要**：研究 Kaggle 上同主題解法，整理主流特徵選擇與模型評估方法（詳見報告）

---

## 🔗 參考資料

- [Kaggle Dataset - Car Price Prediction](https://www.kaggle.com/datasets/hellbuoy/car-price-prediction)
- [scikit-learn LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [scikit-learn Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [statsmodels OLS](https://www.statsmodels.org/stable/regression.html)
