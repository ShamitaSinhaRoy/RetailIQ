# ============================================================
#   CONSUMER BEHAVIOR ANALYSIS IN RETAIL BUSINESS
#   COLAB TRAINING NOTEBOOK — Run cell by cell in Google Colab
# ============================================================

# ── CELL 1: Install Libraries ─────────────────────────────
# Run this cell first!
# !pip install xgboost imbalanced-learn

# ── CELL 2: Import Libraries ──────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, roc_auc_score, roc_curve,
                              precision_score, recall_score, f1_score)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

print("✅ All libraries imported!")

# ── CELL 3: Upload & Load Dataset ─────────────────────────
from google.colab import files
uploaded = files.upload()  # Upload retail_sales_dataset.csv

df = pd.read_csv('retail_sales_dataset.csv')
print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head(3))
print("\nColumns:", df.columns.tolist())

# ── CELL 4: Data Cleaning ─────────────────────────────────
print("Missing values:\n", df.isnull().sum())
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# Drop unnecessary columns
drop_cols = ['City', 'Payment_Method', 'Device_Type', 'Delivery_Time_Days', 'Order_ID']
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

# Parse date
df['Date'] = pd.to_datetime(df['Date'])
df['Month']      = df['Date'].dt.month
df['DayOfWeek']  = df['Date'].dt.dayofweek  # 0=Monday, 6=Sunday
df['DayName']    = df['Date'].dt.day_name()

print(f"✅ After cleaning: {df.shape[0]} rows, {df.shape[1]} columns")
print("Remaining columns:", df.columns.tolist())

# ── CELL 5: Outlier Detection ─────────────────────────────
print("\nOutlier check — Total Amount:")
Q1 = df['Total_Amount'].quantile(0.25)
Q3 = df['Total_Amount'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[(df['Total_Amount'] < Q1 - 1.5*IQR) | (df['Total_Amount'] > Q3 + 1.5*IQR)]
print(f"Outliers found: {len(outliers)} rows")
df = df[~((df['Total_Amount'] < Q1 - 1.5*IQR) | (df['Total_Amount'] > Q3 + 1.5*IQR))]
print(f"✅ After outlier removal: {df.shape[0]} rows")

# ── CELL 6: Feature Engineering ───────────────────────────
# Cart-to-Purchase style ratios
df['Price_Per_Page']       = df['Total_Amount'] / (df['Pages_Viewed'] + 1)
df['Spend_Per_Minute']     = df['Total_Amount'] / (df['Session_Duration_Minutes'] + 1)
df['Discount_Ratio']       = df['Discount_Amount'] / (df['Total_Amount'] + 1)
df['Is_Returning_Customer'] = df['Is_Returning_Customer'].astype(int)

print("✅ New features created:")
print(" - Price_Per_Page")
print(" - Spend_Per_Minute")
print(" - Discount_Ratio")
print(" - Is_Returning_Customer (encoded)")

# ── CELL 7: RFM Segmentation ──────────────────────────────
snapshot_date = df['Date'].max() + pd.Timedelta(days=1)

rfm = df.groupby('Customer_ID').agg(
    Recency   = ('Date',       lambda x: (snapshot_date - x.max()).days),
    Frequency = ('Order_ID' if 'Order_ID' in df.columns else 'Customer_ID', 'count'),
    Monetary  = ('Total_Amount', 'sum')
).reset_index()

# Fix — use index count
rfm = df.groupby('Customer_ID').agg(
    Recency  = ('Date',         lambda x: (snapshot_date - x.max()).days),
    Frequency= ('Total_Amount', 'count'),
    Monetary = ('Total_Amount', 'sum')
).reset_index()

rfm['R_Score'] = pd.qcut(rfm['Recency'],            q=4, labels=[4,3,2,1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=4, labels=[1,2,3,4])
rfm['M_Score'] = pd.qcut(rfm['Monetary'],            q=4, labels=[1,2,3,4])
rfm['RFM_Score'] = rfm['R_Score'].astype(int) + rfm['F_Score'].astype(int) + rfm['M_Score'].astype(int)

def segment_customer(score):
    if score >= 10: return 'Champion'
    elif score >= 7: return 'Loyal'
    elif score >= 5: return 'At Risk'
    else:            return 'Lost'

rfm['Segment'] = rfm['RFM_Score'].apply(segment_customer)
print("✅ RFM Segments:")
print(rfm['Segment'].value_counts())
rfm.to_csv('rfm_segments.csv', index=False)

# ── CELL 8: Create Offer Labels ───────────────────────────
def assign_offer(row):
    if row['Total_Amount'] > 1500:
        return 'Premium Discount'
    elif row['Quantity'] >= 3:
        return 'Buy 1 Get 1'
    elif row['Discount_Amount'] > 0:
        return 'Combo Deal'
    else:
        return 'Standard Offer'

df['Offer_Type'] = df.apply(assign_offer, axis=1)
print("✅ Offer distribution:")
print(df['Offer_Type'].value_counts())

# ── CELL 9: Encode Features ───────────────────────────────
le_gender   = LabelEncoder()
le_category = LabelEncoder()
le_offer    = LabelEncoder()

df['Gender_enc']   = le_gender.fit_transform(df['Gender'])
df['Category_enc'] = le_category.fit_transform(df['Product_Category'])

features = [
    'Age', 'Quantity', 'Unit_Price', 'Total_Amount',
    'Session_Duration_Minutes', 'Pages_Viewed',
    'Is_Returning_Customer', 'Discount_Ratio',
    'Price_Per_Page', 'Spend_Per_Minute',
    'Gender_enc', 'Category_enc', 'Month', 'DayOfWeek'
]

X = df[features]
y = le_offer.fit_transform(df['Offer_Type'])

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"✅ Features ready: {len(features)} features")
print(features)

# ── CELL 10: SMOTE Balancing ──────────────────────────────
print("\nBefore SMOTE:", pd.Series(y).value_counts().to_dict())
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X_scaled, y)
print("After SMOTE:", pd.Series(y_balanced).value_counts().to_dict())
print("✅ Dataset balanced using SMOTE!")

# ── CELL 11: Train/Test Split ─────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
)
print(f"✅ Train: {len(X_train)} | Test: {len(X_test)}")

# ── CELL 12: Train All 3 Models ───────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
    'XGBoost':             XGBClassifier(n_estimators=100, max_depth=6, random_state=42, eval_metric='mlogloss')
}

results = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    preds = m.predict(X_test)
    results[name] = {
        'model':     m,
        'accuracy':  accuracy_score(y_test, preds),
        'precision': precision_score(y_test, preds, average='weighted'),
        'recall':    recall_score(y_test, preds, average='weighted'),
        'f1':        f1_score(y_test, preds, average='weighted'),
    }
    print(f"\n{name}:")
    print(f"  Accuracy:  {results[name]['accuracy']:.2%}")
    print(f"  Precision: {results[name]['precision']:.2%}")
    print(f"  Recall:    {results[name]['recall']:.2%}")
    print(f"  F1 Score:  {results[name]['f1']:.2%}")

# ── CELL 13: Model Comparison Table ───────────────────────
comparison = pd.DataFrame({
    name: {
        'Accuracy':  f"{v['accuracy']:.2%}",
        'Precision': f"{v['precision']:.2%}",
        'Recall':    f"{v['recall']:.2%}",
        'F1 Score':  f"{v['f1']:.2%}",
    } for name, v in results.items()
}).T
print("\n📊 Model Comparison:")
print(comparison)

# Pick best model by F1
best_name  = max(results, key=lambda x: results[x]['f1'])
best_model = results[best_name]['model']
print(f"\n🏆 Best Model: {best_name} (F1: {results[best_name]['f1']:.2%})")

# ── CELL 14: Confusion Matrix ─────────────────────────────
best_preds = best_model.predict(X_test)

plt.figure(figsize=(7, 5))
cm = confusion_matrix(y_test, best_preds)
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=le_offer.classes_,
            yticklabels=le_offer.classes_,
            cmap='Purples')
plt.title(f'Confusion Matrix — {best_name}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("✅ Confusion matrix saved!")

# ── CELL 15: ROC-AUC Curve ────────────────────────────────
from sklearn.preprocessing import label_binarize
n_classes = len(le_offer.classes_)
y_test_bin = label_binarize(y_test, classes=range(n_classes))

if hasattr(best_model, 'predict_proba'):
    y_score = best_model.predict_proba(X_test)
    plt.figure(figsize=(8, 5))
    colors = ['#ff6b35', '#7c3aed', '#10b981', '#f59e0b']
    for i, (cls, color) in enumerate(zip(le_offer.classes_, colors)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        auc = roc_auc_score(y_test_bin[:, i], y_score[:, i])
        plt.plot(fpr, tpr, color=color, lw=2, label=f'{cls} (AUC={auc:.2f})')
    plt.plot([0,1],[0,1],'k--', lw=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves — {best_name}')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=150)
    plt.show()
    print("✅ ROC curve saved!")

# ── CELL 16: Feature Importance ───────────────────────────
if hasattr(best_model, 'feature_importances_'):
    importance = pd.Series(best_model.feature_importances_, index=features).sort_values(ascending=True)
    plt.figure(figsize=(8, 6))
    colors = ['#ff6b35' if v > importance.median() else '#2a2a3d' for v in importance.values]
    importance.plot(kind='barh', color=colors, edgecolor='none')
    plt.title(f'Feature Importance — {best_name}')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    plt.show()
    print("✅ Feature importance chart saved!")
    importance_df = importance.reset_index()
    importance_df.columns = ['Feature', 'Importance']
    importance_df.to_csv('feature_importance.csv', index=False)

# ── CELL 17: Market Basket (Mini) ─────────────────────────
from itertools import combinations
from collections import Counter

# Group by customer and find co-purchased categories
basket = df.groupby('Customer_ID')['Product_Category'].apply(list).reset_index()
pair_counts = Counter()
for cats in basket['Product_Category']:
    unique_cats = list(set(cats))
    if len(unique_cats) > 1:
        for pair in combinations(sorted(unique_cats), 2):
            pair_counts[pair] += 1

top_pairs = pd.DataFrame(pair_counts.most_common(10), columns=['Pair', 'Count'])
top_pairs['Product_A'] = top_pairs['Pair'].apply(lambda x: x[0])
top_pairs['Product_B'] = top_pairs['Pair'].apply(lambda x: x[1])
top_pairs = top_pairs[['Product_A', 'Product_B', 'Count']]
print("✅ Top Product Combos (Market Basket):")
print(top_pairs)
top_pairs.to_csv('market_basket.csv', index=False)

# ── CELL 18: Save Model & Artifacts ───────────────────────
pickle.dump(best_model,  open('offer_model.pkl',    'wb'))
pickle.dump(scaler,      open('scaler.pkl',         'wb'))
pickle.dump(le_gender,   open('le_gender.pkl',      'wb'))
pickle.dump(le_category, open('le_category.pkl',    'wb'))
pickle.dump(le_offer,    open('le_offer.pkl',       'wb'))

# Save model comparison
comparison.to_csv('model_comparison.csv')

print("✅ All model files saved!")

# ── CELL 19: Download Everything ──────────────────────────
from google.colab import files
download_files = [
    'offer_model.pkl', 'scaler.pkl', 'le_gender.pkl',
    'le_category.pkl', 'le_offer.pkl', 'rfm_segments.csv',
    'confusion_matrix.png', 'roc_curve.png',
    'feature_importance.png', 'feature_importance.csv',
    'market_basket.csv', 'model_comparison.csv'
]
for fname in download_files:
    try:
        files.download(fname)
    except:
        print(f"Could not download {fname}")

print("✅ All files downloaded! Place .pkl files in your project's model/ folder.")
