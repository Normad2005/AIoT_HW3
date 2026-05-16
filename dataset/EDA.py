# =========================
# Car Price Prediction - EDA
# =========================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------
# 建立輸出資料夾
# -------------------------
output_dir = "output_images"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# -------------------------
# 載入資料
# -------------------------
df = pd.read_csv("CarPrice_Assignment.csv")

# -------------------------
# 基本資料檢查
# -------------------------
print("資料集 Shape：")
print(df.shape)

print("\n資料型態：")
print(df.dtypes)

print("\n前五筆資料：")
print(df.head())

# -------------------------
# 缺失值檢查
# -------------------------
print("\n缺失值統計：")
print(df.isnull().sum())

# -------------------------
# 描述性統計
# -------------------------
print("\n描述性統計：")
print(df.describe())

# -------------------------
# 數值欄位 Histogram
# -------------------------
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

df[numeric_cols].hist(
    figsize=(18, 15),
    bins=20
)

plt.suptitle("Numerical Feature Distributions")
plt.tight_layout()

# 儲存圖片
plt.savefig(f"{output_dir}/numerical_histograms.png")

plt.close()

# -------------------------
# Price 分布圖
# -------------------------
plt.figure(figsize=(8, 5))

sns.histplot(df['price'], bins=30, kde=True)

plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Count")

# 儲存圖片
plt.savefig(f"{output_dir}/price_distribution.png")

plt.close()

# -------------------------
# Correlation Heatmap
# -------------------------
plt.figure(figsize=(14, 10))

correlation_matrix = df[numeric_cols].corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

# 儲存圖片
plt.savefig(f"{output_dir}/correlation_heatmap.png")

plt.close()

print("\n所有圖表已成功儲存到 output_images 資料夾！")