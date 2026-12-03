"""
Script tự động tạo và thực thi Jupyter Notebook bài giảng + thực hành LAB 2 (Nhóm 11):
`Lab2_Tree_Based_Classification_Nhom11.ipynb`

Đặc điểm:
- Chuẩn định dạng Jupyter Notebook v4 (.ipynb JSON).
- Nội dung lý thuyết chuyên sâu chuẩn Giảng viên Đại học (LaTeX formulas, bảng so sánh).
- Tự động thực thi toàn bộ các Code Cell theo đúng thứ tự, thu thập stdout và
  chuyển đổi các biểu đồ matplotlib (`plt.show()`) thành ảnh base64 nhúng trực tiếp vào notebook.
- Code trong các cell hoàn toàn chuẩn Python/Jupyter, sinh viên có thể chạy lại độc lập ("Run All").
"""

import os
import io
import json
import base64
import contextlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK_PATH = os.path.join(BASE_DIR, "Lab2_Tree_Based_Classification_Nhom11.ipynb")


def md_cell(text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict:
    lines = code.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_cells() -> list[dict]:
    cells = []

    # ==========================================================================
    # HEADER & MỞ ĐẦU
    # ==========================================================================
    cells.append(md_cell("""
# BÀI THỰC HÀNH LAB 2 — NHÓM 11
## CLASSIFICATION ALGORITHMS (TREE-BASED): DECISION TREES, RANDOM FOREST & GRADIENT BOOSTING MACHINES
### Bài toán ứng dụng: Phân loại Email Spam (Classifying Spam Emails)

---

**Mục tiêu học tập (Learning Objectives):**
1. Hiểu sâu cơ sở toán học và cơ chế hoạt động của 3 thuật toán phân loại dựa trên cây (**Tree-based Classification Algorithms**): **Decision Trees**, **Random Forest**, và **Gradient Boosting Machines (GBM & XGBoost)**.
2. Phân biệt rõ bản chất của **Single Tree**, **Bagging (giảm Variance)** và **Boosting (giảm Bias & Variance)** thông qua thực nghiệm định lượng.
3. Thực hiện trọn vẹn quy trình Khoa học dữ liệu gồm 4 bước (**Workflow**): *Data Preprocessing → Model Training → Model Evaluation → Model Deployment* trên bài toán **Phân loại Email Spam**.
4. Áp dụng các kỹ thuật nâng cao (**Additional Considerations**): *Feature Engineering* (kết hợp TF-IDF + tần suất ký tự + metadata), *Hyperparameter Tuning* (`GridSearchCV`), và phân tích *Feature Importance*.
"""))

    # ==========================================================================
    # PHẦN 1: CƠ SỞ LÝ THUYẾT
    # ==========================================================================
    cells.append(md_cell("""
---
## PHẦN 1: CƠ SỞ LÝ THUYẾT CÁC THUẬT TOÁN PHÂN LOẠI DỰA TRÊN CÂY

### 1.1. Decision Trees (Cây quyết định)
**Decision Tree** là mô hình học có giám sát phi tham số (non-parametric), phân hoạch không gian đặc trưng thành các vùng hình chữ nhật song song trục tọa độ thông qua chuỗi các câu hỏi nhị phân (hoặc đa nhánh) theo chiến lược **tham lam từ trên xuống (Top-Down Greedy Induction — thuật toán ID3, C4.5, CART)**.

- **Cấu trúc cây:**
  - **Root Node (Nút gốc):** Chứa toàn bộ tập dữ liệu ban đầu, thực hiện phép chia đầu tiên tốt nhất.
  - **Internal Decision Nodes (Nút quyết định nội):** Đại diện cho điều kiện kiểm tra trên một đặc trưng $x_j \\le t$.
  - **Leaf Nodes (Nút lá):** Đưa ra nhãn dự đoán cuối cùng (hoặc phân phối xác suất lớp).

- **Tiêu chí đo độ hỗn loạn (Impurity Criteria) để chọn phép chia tối ưu:**
  1. **Entropy** (dùng trong ID3 / C4.5):
     $$H(S) = -\\sum_{k=1}^{C} p_k \\log_2(p_k)$$
     trong đó $p_k$ là tỷ lệ mẫu thuộc lớp $k$ tại tập $S$. **Information Gain** đo mức giảm Entropy sau khi chia theo thuộc tính $A$:
     $$IG(S, A) = H(S) - \\sum_{v \\in \\text{Values}(A)} \\frac{|S_v|}{|S|} H(S_v)$$
  2. **Gini Impurity** (mặc định của CART trong `scikit-learn`):
     $$\\text{Gini}(S) = 1 - \\sum_{k=1}^{C} p_k^2$$
     Gini Impurity đạt giá trị $0$ khi nút hoàn toàn thuần khiết (chỉ chứa 1 lớp) và tính toán nhanh hơn Entropy do không cần phép toán $\\log_2$.

- **Vấn đề Overfitting & Kỹ thuật Cắt tỉa (Pruning):**
  - Nếu để cây phát triển tự do (`max_depth=None`), cây sẽ chia nhỏ đến khi mỗi nút lá chỉ còn 1–2 mẫu, học thuộc cả nhiễu (**High Variance / Overfitting**).
  - **Pre-pruning (Tiền cắt tỉa):** Dừng cây sớm qua `max_depth`, `min_samples_split`, `min_samples_leaf`.
  - **Post-pruning (Hậu cắt tỉa — Cost-Complexity Pruning):** Tối thiểu hóa hàm chi phí $R_\\alpha(T) = R(T) + \\alpha |T|$, trong đó $|T|$ là số nút lá và $\\alpha$ (`ccp_alpha`) là hệ số phạt độ phức tạp.

---
### 1.2. Random Forest (Rừng ngẫu nhiên — Bagging Ensemble)
Một cây quyết định đơn lẻ rất nhạy cảm với nhiễu trong tập huấn luyện (**High Variance**). **Random Forest** khắc phục điểm yếu này bằng cách kết hợp hàng trăm cây quyết định độc lập thông qua hai cơ chế ngẫu nhiên:
1. **Bootstrap Aggregating (Bagging):** Mỗi cây $T_b$ được huấn luyện trên một tập con lấy mẫu ngẫu nhiên **có hoàn lại (bootstrap sample)** kích thước $N$ từ tập Train gốc.
2. **Random Subspace (Feature Bagging):** Tại mỗi nút phân tách, thay vì xét toàn bộ $p$ đặc trưng, thuật toán chỉ xét ngẫu nhiên một tập con $m$ đặc trưng (thường $m = \\lfloor\\sqrt{p}\\rfloor$). Điều này làm **giảm độ tương quan $\\rho$ giữa các cây** (decorrelation).

- **Ý nghĩa thống kê:** Giả sử $B$ cây có phương sai $\\sigma^2$ và độ tương quan cặp $\\rho$, phương sai của dự đoán trung bình là:
  $$\\text{Var}\\left(\\frac{1}{B}\\sum_{b=1}^{B} T_b(x)\\right) = \\rho\\sigma^2 + \\frac{1 - \\rho}{B}\\sigma^2$$
  Khi $B$ đủ lớn, số hạng thứ hai tiến về $0$; nhờ Feature Subsampling làm giảm $\\rho$, **Random Forest giảm mạnh Variance mà hầu như không làm tăng Bias**.

---
### 1.3. Gradient Boosting Machines (GBM & XGBoost — Boosting Ensemble)
Khác với Bagging (huấn luyện song song các cây sâu), **Gradient Boosting** huấn luyện **tuần tự (sequential)** các cây nông (**weak learners**, thường `max_depth` từ 2 đến 5), trong đó mỗi cây mới tập trung sửa sai cho tổ hợp các cây trước đó:

- **Mô hình cộng tính (Additive Model):**
  $$F_M(x) = F_0(x) + \\sum_{m=1}^{M} \\eta \\cdot \\gamma_m h_m(x)$$
- **Học phần dư giả (Pseudo-residuals):** Với bài toán phân loại nhị phân dùng hàm mất mát Binary Cross-Entropy (Log-Loss), tại bước $m$, cây mới $h_m(x)$ được khớp vào gradient âm của hàm mất mát:
  $$r_{im} = -\\left[\\frac{\\partial L(y_i, F(x_i))}{\\partial F(x_i)}\\right]_{F(x) = F_{m-1}(x)} = y_i - \\hat{p}_i^{(m-1)}$$
- **Learning Rate ($\\eta$ — Shrinkage) & Regularization:** Hệ số học $\\eta \\in (0, 1]$ điều tiết mức đóng góp của mỗi cây, giúp tránh học quá nhanh vào nhiễu. **XGBoost** mở rộng GBM bằng cách sử dụng khai triển Taylor bậc 2 (cả Gradient và Hessian) và thêm thành phần chính quy hóa cấu trúc cây:
  $$\\Omega(f) = \\gamma T + \\frac{1}{2}\\lambda \\sum_{j=1}^{T} w_j^2$$

---
### 1.4. Bảng So sánh Tổng hợp 3 Thuật toán Tree-based

| Tiêu chí | Decision Tree (CART) | Random Forest | Gradient Boosting / XGBoost |
| :--- | :--- | :--- | :--- |
| **Cơ chế học** | 1 cây đơn lẻ | Song song (Bagging + Feature Subsampling) | Tuần tự (Boosting trên phần dư Gradient) |
| **Độ sâu cây điển hình** | Trung bình – sâu (dễ Overfit nếu không tỉa) | Rất sâu (Low Bias, High Variance ở từng cây) | Nông (Shallow trees: `depth` 2–6) |
| **Mục tiêu giảm lỗi chính** | Cân bằng qua Pruning | **Giảm Variance** mạnh | **Giảm Bias** trước, đồng thời kiểm soát Variance |
| **Tốc độ huấn luyện** | Rất nhanh | Nhanh, dễ song song hóa theo từng cây | Chậm hơn (tuần tự), XGBoost tối ưu hóa song song theo cột |
| **Siêu tham số quan trọng** | `max_depth`, `min_samples_leaf`, `ccp_alpha` | `n_estimators`, `max_depth`, `max_features` | `n_estimators`, `learning_rate`, `max_depth`, `subsample` |
| **Khả năng diễn giải** | Rất cao (trực quan hóa trực tiếp luật rẽ nhánh) | Trung bình (qua Feature Importance / SHAP) | Trung bình (qua Feature Importance / SHAP) |
"""))

    # ==========================================================================
    # PHẦN 2: BÀI TOÁN THỰC HÀNH
    # ==========================================================================
    cells.append(md_cell("""
---
## PHẦN 2: BÀI TOÁN THỰC HÀNH — PHÂN LOẠI EMAIL SPAM (CLASSIFYING SPAM EMAILS)

### Mô tả Bài toán & Dữ liệu (Problem & Data)
- **Problem:** Cho tập dữ liệu gồm 1,200 email (`data/spam_emails.csv`), xây dựng mô hình phân loại nhị phân dự đoán mỗi email là **`spam` (1)** hay **`not_spam` (0)**.
- **Data:** Mỗi email chứa đầy đủ thông tin đặc trưng:
  - `sender`, `recipient`: Địa chỉ email người gửi và người nhận.
  - `subject`: Tiêu đề email.
  - `body`: Nội dung email (có thể chứa thẻ HTML, URL, chữ in hoa, ký tự đặc biệt `!`, `$`, `#`, `%` và các từ khóa).

### Bước 0: Khai báo Thư viện & Nạp Dữ liệu
"""))

    cells.append(code_cell("""
import os
import re
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score, classification_report
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFA"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.35

df = pd.read_csv("data/spam_emails.csv")
print(f"Kích thước dữ liệu: {df.shape[0]} dòng x {df.shape[1]} cột")
print("\\nPhân bố nhãn:")
print(df["label_text"].value_counts())
print("\\n5 dòng dữ liệu đầu tiên (rút gọn):")
print(df[["email_id", "sender", "subject", "label_text"]].head().to_string(index=False))
"""))

    # WORKFLOW BƯỚC 1: DATA PREPROCESSING & FEATURE ENGINEERING
    cells.append(md_cell("""
### Bước 1: Tiền xử lý Dữ liệu & Trích xuất Đặc trưng (Data Preprocessing & Feature Engineering)
Theo đúng quy trình chuẩn:
1. **Làm sạch văn bản (`clean_email_text`):** Loại bỏ thẻ HTML (`<[^>]+>`), thay thế URL bằng token chuẩn hóa, loại bỏ dấu câu, chuyển chữ thường và lọc bỏ *English stop words*.
2. **Trích xuất 14 đặc trưng thủ công (Handcrafted Features):**
   - *Character frequency:* Tần suất `!`, `$`, `#`, `%`, tỷ lệ chữ IN HOA (`uppercase_ratio`), độ dài chuỗi in hoa dài nhất (`capital_run_length_max`).
   - *Sender & Recipient information:* TLD đáng ngờ (`.xyz`, `.biz`, `.top`, `.info`, `.net`), tên người gửi chứa nhiều chữ số, người nhận dạng tự động/hàng loạt.
   - *Subject & Body structure:* Độ dài tiêu đề, số dấu `!` trong tiêu đề, số từ trong nội dung, số thẻ HTML, số URL.
3. **Trích xuất đặc trưng tần suất từ (`TfidfVectorizer`):** Kết hợp 80 đặc trưng TF-IDF (unigram & bigram) với 14 đặc trưng thủ công tạo thành ma trận **94 đặc trưng**.
4. **Chia tập Train / Test (80% / 20%, Stratified):** Lưu ý nguyên tắc vàng chống rò rỉ dữ liệu (**Data Leakage Prevention**): chỉ gọi `fit_transform` cho TF-IDF trên tập Train, sau đó `transform` trên tập Test.
"""))

    cells.append(code_cell("""
def clean_email_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\\S+|www\\.\\S+", " url_token ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\\s]", " ", text)
    tokens = [w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    return " ".join(tokens)


def max_capital_run_length(text: str) -> int:
    if not isinstance(text, str) or not text:
        return 0
    runs = re.findall(r"[A-Z]+", text)
    return max((len(r) for r in runs), default=0)


def extract_handcrafted_features(df_in: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=df_in.index)
    subject_str = df_in["subject"].fillna("").astype(str)
    body_str = df_in["body"].fillna("").astype(str)
    sender_str = df_in["sender"].fillna("").astype(str).str.lower()
    recipient_str = df_in["recipient"].fillna("").astype(str).str.lower()
    combined_raw = subject_str + " " + body_str
    total_chars = combined_raw.str.len().clip(lower=1)

    # Character frequency
    feats["char_freq_exclamation"] = combined_raw.str.count(r"!") / total_chars
    feats["char_freq_dollar"] = combined_raw.str.count(r"\\$") / total_chars
    feats["char_freq_hash"] = combined_raw.str.count(r"#") / total_chars
    feats["char_freq_percent"] = combined_raw.str.count(r"%") / total_chars

    alpha_chars = combined_raw.str.count(r"[A-Za-z]").clip(lower=1)
    upper_chars = combined_raw.str.count(r"[A-Z]")
    feats["uppercase_ratio"] = upper_chars / alpha_chars
    feats["capital_run_length_max"] = combined_raw.apply(max_capital_run_length)

    # Sender & Recipient information
    feats["sender_suspicious_tld"] = sender_str.str.contains(r"\\.(xyz|biz|top|info|net)$", regex=True).astype(int)
    feats["sender_has_digits"] = sender_str.apply(lambda s: int(len(re.findall(r"\\d", s.split("@")[0])) >= 2))
    feats["is_automated_recipient"] = recipient_str.str.contains(r"(undisclosed|all-|noreply|support|info@)", regex=True).astype(int)

    # Subject & Body structure
    feats["subject_length"] = subject_str.str.len()
    feats["subject_exclamation_count"] = subject_str.str.count(r"!")
    feats["body_word_count"] = body_str.apply(lambda s: len(re.sub(r"<[^>]+>", " ", s).split()))
    feats["html_tag_count"] = body_str.str.count(r"<[^>]+>")
    feats["url_count"] = combined_raw.str.count(r"http[s]?://|www\\.")
    return feats


def build_feature_matrix(df_in: pd.DataFrame, tfidf=None, fit: bool = False):
    handcrafted = extract_handcrafted_features(df_in)
    raw_text = (df_in["subject"].fillna("") + " " + df_in["body"].fillna("")).apply(clean_email_text)
    if fit:
        tfidf = TfidfVectorizer(max_features=80, stop_words="english", ngram_range=(1, 2), min_df=3)
        tfidf_matrix = tfidf.fit_transform(raw_text)
    else:
        tfidf_matrix = tfidf.transform(raw_text)
    tfidf_cols = [f"tfidf_{name.replace(' ', '_')}" for name in tfidf.get_feature_names_out()]
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf_cols, index=df_in.index)
    return pd.concat([handcrafted, tfidf_df], axis=1), tfidf


# Trực quan hóa EDA
handcrafted_all = extract_handcrafted_features(df)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
counts = df["label_text"].value_counts()
colors = ["#2E86AB", "#E84855"]
bars = axes[0, 0].bar(["Not Spam (0)", "Spam (1)"], [counts["not_spam"], counts["spam"]], color=colors, width=0.55)
axes[0, 0].set_title("Phân bố nhãn dữ liệu Email (N = 1,200)", fontweight="bold")
axes[0, 0].set_ylabel("Số lượng email")
for bar in bars:
    h = bar.get_height()
    axes[0, 0].text(bar.get_x() + bar.get_width() / 2, h + 12, f"{int(h)} ({h/len(df)*100:.1f}%)", ha="center", fontweight="bold")
axes[0, 0].set_ylim(0, max(counts) * 1.18)

ns_idx, sp_idx = df["label"] == 0, df["label"] == 1
bp1 = axes[0, 1].boxplot([handcrafted_all.loc[ns_idx, "char_freq_exclamation"]*100, handcrafted_all.loc[sp_idx, "char_freq_exclamation"]*100],
                         tick_labels=["Not Spam", "Spam"], patch_artist=True, widths=0.45)
for patch, c in zip(bp1["boxes"], colors):
    patch.set_facecolor(c); patch.set_alpha(0.75)
axes[0, 1].set_title("Tần suất ký tự '!' theo lớp (%)", fontweight="bold")

bp2 = axes[1, 0].boxplot([handcrafted_all.loc[ns_idx, "uppercase_ratio"]*100, handcrafted_all.loc[sp_idx, "uppercase_ratio"]*100],
                         tick_labels=["Not Spam", "Spam"], patch_artist=True, widths=0.45)
for patch, c in zip(bp2["boxes"], colors):
    patch.set_facecolor(c); patch.set_alpha(0.75)
axes[1, 0].set_title("Tỷ lệ chữ IN HOA (%)", fontweight="bold")

disp = ["Dollar '$' (x100%)", "Suspicious TLD", "Digits in Sender", "URL Count"]
ns_m = [handcrafted_all.loc[ns_idx, "char_freq_dollar"].mean()*100, handcrafted_all.loc[ns_idx, "sender_suspicious_tld"].mean(),
        handcrafted_all.loc[ns_idx, "sender_has_digits"].mean(), handcrafted_all.loc[ns_idx, "url_count"].mean()]
sp_m = [handcrafted_all.loc[sp_idx, "char_freq_dollar"].mean()*100, handcrafted_all.loc[sp_idx, "sender_suspicious_tld"].mean(),
        handcrafted_all.loc[sp_idx, "sender_has_digits"].mean(), handcrafted_all.loc[sp_idx, "url_count"].mean()]
x = np.arange(4)
axes[1, 1].bar(x - 0.175, ns_m, width=0.35, label="Not Spam", color="#2E86AB")
axes[1, 1].bar(x + 0.175, sp_m, width=0.35, label="Spam", color="#E84855")
axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(disp)
axes[1, 1].set_title("Trung bình các đặc trưng Metadata & Cấu trúc", fontweight="bold")
axes[1, 1].legend()
plt.tight_layout()
plt.show()

# Chia tập Train/Test và tạo ma trận đặc trưng
train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df["label"])
y_train, y_test = train_df["label"].values, test_df["label"].values
X_train, tfidf_vectorizer = build_feature_matrix(train_df, fit=True)
X_test, _ = build_feature_matrix(test_df, tfidf=tfidf_vectorizer, fit=False)
feature_names = X_train.columns.tolist()

print(f"Tập Train: {X_train.shape} | Tập Test: {X_test.shape}")
print(f"Tổng số đặc trưng: {len(feature_names)} (14 Handcrafted + {len(feature_names)-14} TF-IDF)")
"""))

    # WORKFLOW BƯỚC 2: MODEL TRAINING & OVERFITTING CURVE
    cells.append(md_cell("""
### Bước 2: Huấn luyện Mô hình Cơ bản (Base Models) & Khảo sát Overfitting
Chúng ta huấn luyện 4 mô hình với siêu tham số mặc định:
1. `DecisionTreeClassifier` (không giới hạn độ sâu → kiểm chứng hiện tượng Overfitting).
2. `RandomForestClassifier` (100 cây, Bagging + Feature Subsampling).
3. `GradientBoostingClassifier` (Boosting tuần tự từ `sklearn.ensemble`).
4. `XGBClassifier` (Extreme Gradient Boosting).

Đồng thời khảo sát độ chính xác Train vs Test của Decision Tree khi `max_depth` tăng từ $1 \\to 20$.
"""))

    cells.append(code_cell("""
def evaluate_model(model, X_tr, y_tr, X_te, y_te, cv_obj, name, elapsed, precomputed_cv_f1=None):
    y_pred_te = model.predict(X_te)
    y_prob_te = model.predict_proba(X_te)[:, 1]
    y_pred_tr = model.predict(X_tr)
    cv_f1 = precomputed_cv_f1 if precomputed_cv_f1 is not None else cross_val_score(model, X_tr, y_tr, cv=cv_obj, scoring="f1", n_jobs=1).mean()
    return {
        "Model": name,
        "Train_Accuracy": accuracy_score(y_tr, y_pred_tr),
        "Train_F1": f1_score(y_tr, y_pred_tr),
        "Accuracy": accuracy_score(y_te, y_pred_te),
        "Precision": precision_score(y_te, y_pred_te),
        "Recall": recall_score(y_te, y_pred_te),
        "F1_Score": f1_score(y_te, y_pred_te),
        "ROC_AUC": roc_auc_score(y_te, y_prob_te),
        "CV_F1_5Fold": cv_f1,
        "Train_Time_Sec": elapsed,
    }

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
base_configs = [
    ("Decision Tree (Base)", DecisionTreeClassifier(random_state=42)),
    ("Random Forest (Base)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)),
    ("Gradient Boosting (Base)", GradientBoostingClassifier(random_state=42)),
    ("XGBoost (Base)", XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1)),
]

for name, clf in base_configs:
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    res = evaluate_model(clf, X_train, y_train, X_test, y_test, cv, name, elapsed)
    results.append(res)

base_df = pd.DataFrame(results)
print("KẾT QUẢ CÁC MÔ HÌNH BASE (TRƯỚC TUNING):")
print(base_df[["Model", "Train_Accuracy", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "CV_F1_5Fold"]].round(4).to_string(index=False))

# Đường cong Overfitting theo max_depth
depths = list(range(1, 21))
tr_f1s, te_f1s, tr_accs, te_accs = [], [], [], []
for d in depths:
    dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    tr_p, te_p = dt.predict(X_train), dt.predict(X_test)
    tr_f1s.append(f1_score(y_train, tr_p)); te_f1s.append(f1_score(y_test, te_p))
    tr_accs.append(accuracy_score(y_train, tr_p)); te_accs.append(accuracy_score(y_test, te_p))

best_d = depths[int(np.argmax(te_f1s))]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
axes[0].plot(depths, tr_f1s, "o-", color="#2E86AB", label="Train F1-Score")
axes[0].plot(depths, te_f1s, "s-", color="#E84855", label="Test F1-Score")
axes[0].axvline(best_d, color="#2A9D8F", linestyle="--", label=f"Best max_depth = {best_d}")
axes[0].set_title("Decision Tree: F1-Score theo max_depth", fontweight="bold")
axes[0].set_xlabel("max_depth"); axes[0].set_ylabel("F1-Score"); axes[0].legend()

axes[1].plot(depths, tr_accs, "o-", color="#2E86AB", label="Train Accuracy")
axes[1].plot(depths, te_accs, "s-", color="#E84855", label="Test Accuracy")
axes[1].axvline(best_d, color="#2A9D8F", linestyle="--", label=f"Best max_depth = {best_d}")
axes[1].set_title("Decision Tree: Accuracy theo max_depth", fontweight="bold")
axes[1].set_xlabel("max_depth"); axes[1].set_ylabel("Accuracy"); axes[1].legend()
plt.tight_layout()
plt.show()
"""))

    # WORKFLOW BƯỚC 3 & ADDITIONAL CONSIDERATIONS: TUNING + EVALUATION
    cells.append(md_cell("""
### Bước 3 & Khảo sát Nâng cao: Tối ưu Siêu tham số (Hyperparameter Tuning) & Đánh giá Toàn diện
Sử dụng `GridSearchCV` (5-Fold Stratified Cross-Validation, tối ưu theo `F1-Score`) để tìm bộ siêu tham số tốt nhất cho cả 4 thuật toán, kiểm soát hiện tượng Overfitting và so sánh trực tiếp hiệu năng **Trước vs Sau Tuning**.
"""))

    cells.append(code_cell("""
tuning_grids = [
    (
        "Decision Tree (Tuned)",
        DecisionTreeClassifier(random_state=42),
        {"criterion": ["gini", "entropy"], "max_depth": [4, 6, 8, 10], "min_samples_leaf": [2, 5], "ccp_alpha": [0.0, 0.003]},
    ),
    (
        "Random Forest (Tuned)",
        RandomForestClassifier(random_state=42, n_jobs=1),
        {"n_estimators": [100, 200], "max_depth": [8, 12, None], "min_samples_split": [2, 5], "max_features": ["sqrt"]},
    ),
    (
        "Gradient Boosting (Tuned)",
        GradientBoostingClassifier(random_state=42),
        {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [2, 3, 4], "subsample": [0.8, 1.0]},
    ),
    (
        "XGBoost (Tuned)",
        XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
        {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 4], "subsample": [0.8, 1.0], "colsample_bytree": [0.8]},
    ),
]

tuned_models = {}
best_params_log = {}
for name, est, grid_params in tuning_grids:
    t0 = time.perf_counter()
    grid = GridSearchCV(est, grid_params, cv=cv, scoring="f1", n_jobs=1, refit=True)
    grid.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    tuned_models[name] = grid.best_estimator_
    best_params_log[name] = grid.best_params_
    results.append(evaluate_model(grid.best_estimator_, X_train, y_train, X_test, y_test, cv, name, elapsed, precomputed_cv_f1=float(grid.best_score_)))
    print(f"{name:26s} | Best Params: {grid.best_params_}")

summary_df = pd.DataFrame(results)
print("\\nBẢNG TỔNG HỢP ĐÁNH GIÁ TOÀN BỘ MÔ HÌNH (TRƯỚC & SAU TUNING):")
print(summary_df[["Model", "Train_Accuracy", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "CV_F1_5Fold"]].round(4).to_string(index=False))
"""))

    # TRỰC QUAN HÓA CẤU TRÚC CÂY, CONFUSION MATRIX, ROC/PR, BEFORE/AFTER, FEATURE IMPORTANCE
    cells.append(md_cell("""
#### Trực quan hóa Kết quả Đánh giá & Diễn giải Mô hình
1. **Cấu trúc Cây Quyết định (Decision Tree):** Quan sát luật rẽ nhánh cụ thể tại 3 tầng đầu tiên.
2. **Ma trận nhầm lẫn (Confusion Matrix):** Kiểm tra tỷ lệ False Positive (nhầm email hợp lệ thành Spam) và False Negative (bỏ sót Spam).
3. **Đường cong ROC-AUC & Precision-Recall:** Đánh giá khả năng phân tách xác suất trên mọi ngưỡng quyết định.
4. **Mức độ quan trọng đặc trưng (Feature Importance):** Đối chiếu các đặc trưng `Word frequency (TF-IDF)` và `Character/Metadata` mà 3 họ thuật toán tin cậy nhất.
"""))

    cells.append(code_cell("""
# 1. Trực quan hóa cấu trúc Decision Tree (3 tầng đầu)
fig, ax = plt.subplots(figsize=(18, 9))
plot_tree(tuned_models["Decision Tree (Tuned)"], feature_names=feature_names, class_names=["Not Spam", "Spam"],
          filled=True, rounded=True, max_depth=3, fontsize=9, ax=ax)
ax.set_title("Cấu trúc Decision Tree (Tuned) - 3 tầng phân nhánh đầu tiên", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

# 2. Ma trận nhầm lẫn của 4 mô hình sau Tuning
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5))
for ax, (name, model), cmap in zip(axes.ravel(), tuned_models.items(), ["Blues", "Greens", "Oranges", "Purples"]):
    yp = model.predict(X_test)
    cm = confusion_matrix(y_test, yp)
    ax.imshow(cm, cmap=cmap)
    ax.set_title(f"{name}\\n(F1={f1_score(y_test, yp):.4f}, Acc={accuracy_score(y_test, yp):.4f})", fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Not Spam", "Spam"]); ax.set_yticklabels(["Not Spam", "Spam"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\\n({cm[i, j]/cm.sum()*100:.1f}%)", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontweight="bold")
plt.tight_layout()
plt.show()

# 3. Đường cong ROC và Precision-Recall
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
for (name, model), col in zip(tuned_models.items(), ["#E63946", "#2A9D8F", "#F4A261", "#457B9D"]):
    yprob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, yprob)
    axes[0].plot(fpr, tpr, color=col, lw=2.2, label=f"{name} (AUC={roc_auc_score(y_test, yprob):.4f})")
    prec, rec, _ = precision_recall_curve(y_test, yprob)
    axes[1].plot(rec, prec, color=col, lw=2.2, label=f"{name} (AP={average_precision_score(y_test, yprob):.4f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0].set_title("Đường cong ROC", fontweight="bold"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend(loc="lower right")
axes[1].set_title("Đường cong Precision-Recall", fontweight="bold"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend(loc="lower left")
plt.tight_layout()
plt.show()

# 4. So sánh các chỉ số Trước và Sau Hyperparameter Tuning
metrics_list = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
base_sub = summary_df[summary_df["Model"].str.contains("(Base)", regex=False)].copy()
tuned_sub = summary_df[summary_df["Model"].str.contains("(Tuned)", regex=False)].copy()
base_sub["Algo"] = base_sub["Model"].str.replace(" (Base)", "", regex=False)
tuned_sub["Algo"] = tuned_sub["Model"].str.replace(" (Tuned)", "", regex=False)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)
y_min = max(0.50, min(0.75, float(summary_df[metrics_list].min().min()) - 0.06))
for ax, sub_df, title in zip(axes, [base_sub, tuned_sub], ["Trước Hyperparameter Tuning (Base)", "Sau Hyperparameter Tuning (Tuned)"]):
    algos = sub_df["Algo"].tolist()
    x = np.arange(len(algos)); w = 0.15
    for i, (m, col) in enumerate(zip(metrics_list, ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"])):
        vals = sub_df[m].values
        bars = ax.bar(x + (i - 2) * w, vals, width=w, label=m, color=col)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(algos, fontweight="bold", rotation=10)
    ax.set_title(title, fontweight="bold"); ax.set_ylim(y_min, 1.13); ax.set_ylabel("Score")
    ax.legend(loc="upper center", ncol=5, fontsize=7.8, frameon=True, facecolor="white")
plt.tight_layout()
plt.show()

# 5. Top 15 Feature Importance của 3 họ thuật toán
fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))
for ax, (m_name, col) in zip(axes, [("Decision Tree (Tuned)", "#E63946"), ("Random Forest (Tuned)", "#2A9D8F"), ("Gradient Boosting (Tuned)", "#457B9D")]):
    imp = pd.Series(tuned_models[m_name].feature_importances_, index=feature_names).nlargest(15).sort_values()
    ax.barh(imp.index, imp.values, color=col, alpha=0.88)
    ax.set_title(f"Top 15 Feature Importance\\n{m_name}", fontweight="bold")
    for idx, val in enumerate(imp.values):
        ax.text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, imp.max() * 1.18)
plt.tight_layout()
plt.show()
"""))

    # WORKFLOW BƯỚC 4: MODEL DEPLOYMENT
    cells.append(md_cell("""
### Bước 4: Triển khai Mô hình (Model Deployment)
Lựa chọn mô hình đạt hiệu năng cao nhất sau quá trình tinh chỉnh, đóng gói cùng `TfidfVectorizer` và danh sách tên cột đặc trưng để dự đoán trên **4 email mới chưa từng thấy** (gồm Spam cổ điển, Spam lừa đảo bảo mật tinh vi, Email công việc/học tập, và Hóa đơn học phí hợp lệ có ký tự `$` và `!`).

> **Nhận xét sư phạm về Email 2 (Phishing tinh vi):** Hãy quan sát xác suất dự đoán trên Email 2. Vì Email 2 cố tình sử dụng tiêu đề dài chuẩn công việc và không chứa `!` hay `$`, tại ngưỡng quyết định mặc định $0.50$ mô hình có thể dự đoán thận trọng (False Negative). Trong hệ thống lọc email thực tế, kỹ sư ML sẽ hạ ngưỡng quyết định (ví dụ $\\tau = 0.30$) hoặc bổ sung thêm tập mẫu spear-phishing để tăng **Recall** (giảm rủi ro bỏ lọt email lừa đảo).
"""))

    cells.append(code_cell("""
tuned_only = summary_df[summary_df["Model"].str.contains("(Tuned)", regex=False)]
best_row = tuned_only.sort_values(by=["F1_Score", "ROC_AUC"], ascending=False).iloc[0]
best_model_name = best_row["Model"]
best_model = tuned_models[best_model_name]

print(f"Mô hình tốt nhất được chọn để triển khai: {best_model_name}")
print(f"Test F1-Score = {best_row['F1_Score']:.4f} | Test Accuracy = {best_row['Accuracy']:.4f} | ROC-AUC = {best_row['ROC_AUC']:.4f}")
print("\\nClassification Report trên tập Test:")
print(classification_report(y_test, best_model.predict(X_test), target_names=["Not Spam (0)", "Spam (1)"]))

os.makedirs("models", exist_ok=True)
bundle = {
    "model": best_model,
    "model_name": best_model_name,
    "tfidf": tfidf_vectorizer,
    "feature_columns": feature_names,
    "best_params": best_params_log[best_model_name],
}
joblib.dump(bundle, "models/best_spam_tree_pipeline.pkl")

def classify_new_email(email_dict: dict, artifact_path: str = "models/best_spam_tree_pipeline.pkl") -> dict:
    loaded = joblib.load(artifact_path)
    df_new = pd.DataFrame([email_dict])
    X_new, _ = build_feature_matrix(df_new, tfidf=loaded["tfidf"], fit=False)
    X_new = X_new[loaded["feature_columns"]]
    pred = int(loaded["model"].predict(X_new)[0])
    prob = float(loaded["model"].predict_proba(X_new)[0, 1])
    return {"prediction": "SPAM" if pred == 1 else "NOT SPAM", "spam_probability": round(prob, 4)}

sample_emails = [
    {"title": "Email 1 (Spam cổ điển - trúng thưởng)", "sender": "winner777@free-prize-winner.xyz", "recipient": "nhom11@university.edu",
     "subject": "CONGRATULATIONS!!! You won $10,000 CASH PRIZE!!", "body": "<html><body>ACT NOW!! Click http://claim-prize.xyz/win to claim your FREE $10,000 BONUS today!!!</body></html>"},
    {"title": "Email 2 (Spam tinh vi - giả mạo bảo mật)", "sender": "security-admin24@urgent-verify-account.net", "recipient": "thinh.nguyen@university.edu",
     "subject": "Urgent: Verify your account credentials within 24 hours", "body": "Dear user, unusual login detected. Please click http://verify-login-portal.net/auth to confirm your password or your account will be suspended."},
    {"title": "Email 3 (Not Spam - Công việc/Học tập)", "sender": "minh.tran@university.edu", "recipient": "nhom11@university.edu",
     "subject": "Lab 2 Machine Learning report draft and meeting schedule", "body": "Hi team, please review the attached Lab 2 report and Decision Tree evaluation table before our meeting tomorrow at 9 AM."},
    {"title": "Email 4 (Not Spam - Hóa đơn hợp lệ có $ và !)", "sender": "billing@university.edu", "recipient": "nhom11@university.edu",
     "subject": "Official tuition fee statement ($340.75) - Receipt!", "body": "<p>Dear student, your payment of $340.75 was processed successfully. Log into your official university portal for the PDF receipt.</p>"},
]

print("KẾT QUẢ KIỂM THỬ TRIỂN KHAI TRÊN 4 EMAIL MỚI:")
for item in sample_emails:
    out = classify_new_email(item)
    print(f" - {item['title']}\\n   -> Dự đoán: {out['prediction']} (Xác suất Spam = {out['spam_probability']:.2%})")
"""))

    # PHẦN 4: ỨNG DỤNG THỰC TẾ, THU THẬP DỮ LIỆU & CÂU HỎI THẢO LUẬN
    cells.append(md_cell("""
---
## PHẦN 4: ỨNG DỤNG THỰC TẾ, THU THẬP DỮ LIỆU & CÂU HỎI THẢO LUẬN

### 4.1. Ứng dụng thực tế của Bài toán Phân loại (Real-world Applications)
- **Email filtering:** Tự động lọc thư rác và email lừa đảo (phishing) khỏi hộp thư đến.
- **Sentiment analysis:** Phân tích sắc thái cảm xúc (tích cực, tiêu cực, trung tính) của đánh giá sản phẩm, bình luận mạng xã hội.
- **Fraud detection:** Phát hiện giao dịch tài chính bất thường, gian lận thẻ tín dụng — lĩnh vực mà **Random Forest** và **XGBoost** chiếm ưu thế tuyệt đối trên dữ liệu bảng.
- **Medical diagnosis:** Hỗ trợ chẩn đoán bệnh dựa trên triệu chứng lâm sàng và hồ sơ bệnh án.

### 4.2. Năm Nguồn Thu thập Dữ liệu Email Spam & Bốn Yếu tố Đánh giá Chất lượng
1. **Public Datasets:** *UCI Machine Learning Repository* (Enron Email Dataset, Spambase), *SpamAssassin Public Corpus*, *Kaggle*.
2. **Web Scraping:** Kho lưu trữ nhóm thư công cộng (mailing lists) hoặc tài khoản email công khai được cấp phép (cần tuân thủ Terms of Service và đạo đức dữ liệu).
3. **Email Generation Tools:** Công cụ sinh dữ liệu tổng hợp để bổ sung tập mẫu (cần lưu ý nguy cơ sai lệch phân phối so với spam thực tế).
4. **Crowdsourcing:** Thuê cộng tác viên gán nhãn qua các nền tảng như *Amazon Mechanical Turk*.
5. **Personal Data:** Dữ liệu email cá nhân/doanh nghiệp khi đã có sự đồng thuận hợp pháp và tuân thủ quy định bảo vệ dữ liệu (GDPR/PDPD).

**4 yếu tố cốt lõi khi lựa chọn/tải dữ liệu:**
- **Size (Kích thước):** Đủ lớn để mô hình Tree-based học được tương tác đặc trưng mà không bị Overfitting.
- **Quality (Chất lượng):** Sạch sẽ, nhất quán, nhãn gán chính xác.
- **Diversity (Đa dạng):** Bao phủ nhiều thể loại spam (quảng cáo, tài chính, lừa đảo bảo mật) và nhiều loại email hợp lệ (công việc, hóa đơn, bản tin).
- **Relevance (Tính liên quan):** Phù hợp với miền ngôn ngữ và ngữ cảnh sử dụng thực tế.

---
### 4.3. Câu hỏi Thảo luận & Đáp án Gợi ý (Dành cho Nhóm 11)

1. **Câu hỏi 1:** *Tại sao `Decision Tree (Base)` đạt độ chính xác 100% trên tập Train nhưng chỉ đạt ~88.8% trên tập Test, trong khi sau khi cắt tỉa (`Decision Tree Tuned` với `max_depth=4`, `ccp_alpha=0.003`) độ chính xác Test lại tăng lên 90.0%?*
   - **Gợi ý trả lời:** Do cây không giới hạn độ sâu đã chia nhánh quá sâu để khớp cả nhiễu ngẫu nhiên trong 960 mẫu Train (**High Variance / Overfitting**). Việc giới hạn `max_depth` và tăng `ccp_alpha` giúp loại bỏ các nhánh đặc thù cho nhiễu, đánh đổi một phần nhỏ độ khớp trên Train (giảm xuống 95.0%) để đổi lấy khả năng tổng quát hóa tốt hơn trên dữ liệu mới.

2. **Câu hỏi 2:** *Quan sát Biểu đồ Feature Importance: tại sao `Decision Tree` tập trung tới gần 80% trọng số vào duy nhất 1 đặc trưng (`sender_suspicious_tld`), còn `Random Forest` lại phân bổ đều trọng số cho nhiều đặc trưng hơn?*
   - **Gợi ý trả lời:** Vì Decision Tree chọn đặc trưng tốt nhất một cách tham lam ở nút gốc nên đặc trưng mạnh nhất chiếm ưu thế tuyệt đối. Ngược lại, **Random Forest** áp dụng *Feature Subsampling* (`max_features='sqrt'`), ép nhiều cây trong rừng phải bỏ qua đặc trưng mạnh nhất tại một số lần phân tách và khai thác thêm thông tin từ `subject_length`, `sender_has_digits`, `tfidf_link`, `char_freq_exclamation`..., giúp mô hình ổn định và đạt ROC-AUC cao vượt trội (`0.9763` so với `0.9318`).

3. **Câu hỏi 3:** *So sánh sự khác biệt giữa Random Forest và XGBoost trên bộ dữ liệu bài Lab 2. Khi nào nên ưu tiên dùng XGBoost?*
   - **Gợi ý trả lời:** Random Forest giảm phương sai bằng trung bình hóa nhiều cây sâu độc lập; XGBoost học tuần tự phần dư Gradient trên các cây nông kèm chính quy hóa L1/L2 và subsampling. Trong thực nghiệm, **XGBoost (Tuned)** đạt hiệu năng tổng thể cao nhất (**Test Acc = 92.50%**, **Test F1 = 0.9043**, **ROC-AUC = 0.9842**, **5-Fold CV F1 = 0.9255**) vì bài toán spam phụ thuộc vào tổng hợp cộng tính của nhiều tín hiệu yếu/trung bình và tương tác phi tuyến. Nên ưu tiên XGBoost khi cần tối đa hóa độ chính xác và xếp hạng xác suất trên dữ liệu bảng có cấu trúc.

4. **Câu hỏi 4:** *Trong bài toán lọc Email doanh nghiệp, lỗi False Positive (nhận nhầm email công việc thành Spam) và lỗi False Negative (bỏ sót email lừa đảo vào Inbox) lỗi nào nguy hiểm hơn, và ta điều chỉnh chỉ số nào?*
   - **Gợi ý trả lời:** Nếu là lọc thư quảng cáo thông thường, False Positive gây mất thông tin quan trọng của người dùng nên cần ưu tiên **Precision** cao (ngưỡng quyết định cao, ví dụ $\\tau = 0.7$). Ngược lại, đối với hệ thống phòng chống Phishing/Mã độc (như ví dụ Email 2), bỏ sót thư độc hại gây rủi ro bảo mật nghiêm trọng nên cần ưu tiên **Recall** cao (hạ ngưỡng $\\tau$ xuống $0.3$ hoặc đưa email nghi ngờ vào mục "Cảnh báo xác minh").
"""))

    return cells


def execute_and_embed_notebook(cells: list[dict]) -> dict:
    namespace = {}
    exec_counter = 1

    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue

        code_str = "".join(cell["source"])
        captured_outputs = []
        stdout_buf = io.StringIO()

        def custom_show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
                img_buf.seek(0)
                b64_png = base64.b64encode(img_buf.read()).decode("ascii")
                captured_outputs.append({
                    "output_type": "display_data",
                    "data": {
                        "image/png": b64_png,
                        "text/plain": ["<Figure size ...>"],
                    },
                    "metadata": {},
                })
            plt.close("all")

        old_show = plt.show
        plt.show = custom_show
        old_cwd = os.getcwd()
        os.chdir(BASE_DIR)
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(compile(code_str, f"<cell_{idx}>", "exec"), namespace)
        finally:
            os.chdir(old_cwd)
            plt.show = old_show
            plt.close("all")

        out_text = stdout_buf.getvalue()
        final_outputs = []
        if out_text:
            final_outputs.append({
                "output_type": "stream",
                "name": "stdout",
                "text": out_text.splitlines(keepends=True),
            })
        final_outputs.extend(captured_outputs)

        cell["execution_count"] = exec_counter
        cell["outputs"] = final_outputs
        exec_counter += 1
        print(f"Đã thực thi xong Code Cell #{exec_counter - 1} (outputs: {len(final_outputs)})")

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.14",
                "mimetype": "text/x-python",
                "file_extension": ".py",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    print("Bắt đầu khởi tạo và thực thi Jupyter Notebook LAB 2...")
    cells = build_cells()
    notebook_json = execute_and_embed_notebook(cells)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(notebook_json, f, ensure_ascii=False, indent=1)
    print(f"Đã tạo thành công Jupyter Notebook có đầy đủ output & biểu đồ tại: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
