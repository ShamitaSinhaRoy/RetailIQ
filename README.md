# Consumer Behavior Analysis in Retail Business
## Setup & Run Guide

---

## 📁 Folder Structure
```
retailiq_final/
├── data/
│   └── retail_sales_dataset.csv        ← your dataset here
├── model/
│   ├── offer_model.pkl                 ← download from Colab
│   ├── scaler.pkl
│   ├── le_gender.pkl
│   ├── le_category.pkl
│   ├── le_offer.pkl
│   ├── rfm_segments.csv
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── market_basket.csv
├── pages/
│   ├── 1_Introduction.py
│   ├── 2_Sales_Analysis.py
│   ├── 3_Smart_Offers.py
│   ├── 4_RFM_Segments.py
│   ├── 5_Model_Performance.py
│   └── 6_Feedback.py
├── streamlit_app.py
├── COLAB_TRAINING.py
└── README.md
```

---

## 🚀 Step-by-Step

### Step 1 — Train in Google Colab
1. Open https://colab.research.google.com
2. Create a new notebook
3. Copy each cell from `COLAB_TRAINING.py` into separate cells
4. Run Cell 1 first: `!pip install xgboost imbalanced-learn`
5. Upload `retail_sales_dataset.csv` when prompted
6. Run all cells
7. Download all files when prompted

### Step 2 — Set Up Folders
1. Place `retail_sales_dataset.csv` in `data/`
2. Place all `.pkl` files + `.csv` + `.png` files in `model/`

### Step 3 — Install Requirements
```bash
pip install streamlit pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn
```

### Step 4 — Run
```bash
streamlit run streamlit_app.py
```
Opens at: http://localhost:8501

---

## 📊 Pages
| Page | Description |
|------|-------------|
| Introduction | Project overview + clickable navigation |
| Sales Analysis | Revenue, trends, heatmap, day of week, session analysis |
| Smart Offers | ML offer predictions + discount calculator + market basket |
| RFM Segments | Champion/Loyal/At Risk/Lost with strategies |
| Model Performance | Accuracy, ROC curves, confusion matrix, feature importance |
| Feedback | Retailer feedback form with summary stats |

---

## 🤖 ML Details
- **Models:** Logistic Regression, Random Forest, XGBoost
- **Best model:** Auto-selected by F1 Score
- **Balancing:** SMOTE oversampling
- **Features:** Age, Quantity, Unit Price, Total Amount, Session Duration, Pages Viewed, Returning Customer, Discount Ratio, Gender, Category, Month, Day of Week
- **Evaluation:** Accuracy, Precision, Recall, F1, ROC-AUC
