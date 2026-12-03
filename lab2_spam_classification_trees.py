"""
LAB 2 (Nhóm 11): Thuật toán Phân loại dựa trên Cây (Tree-based Classification Algorithms)
Bài toán: Phân loại Email Spam (Classifying Spam Emails)
Thuật toán:
  1. Decision Tree (CART)
  2. Random Forest (Bagging Ensemble)
  3. Gradient Boosting Machines (GBM & XGBoost)

Quy trình thực hiện (Workflow):
  Bước 1: Data Preprocessing & Feature Engineering
  Bước 2: Model Training (Base models + Depth/Overfitting analysis)
  Bước 3: Hyperparameter Tuning (GridSearchCV 5-fold) & Model Evaluation (7 biểu đồ + CSV)
  Bước 4: Model Deployment (Lưu mô hình tốt nhất & kiểm thử dự đoán email mới)
"""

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

# Cấu hình thẩm mỹ cho matplotlib
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFA"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.35
plt.rcParams["font.size"] = 10

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "spam_emails.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_spam_tree_pipeline.pkl")


# ==============================================================================
# BƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU & TRÍCH XUẤT ĐẶC TRƯNG (DATA PREPROCESSING)
# ==============================================================================

def clean_email_text(text: str) -> str:
    """
    Làm sạch văn bản email:
    - Loại bỏ thẻ HTML (<...>)
    - Loại bỏ URL
    - Loại bỏ dấu câu và chữ số đứng riêng
    - Chuyển về chữ thường và loại bỏ English stop words
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " url_token ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    return " ".join(tokens)


def max_capital_run_length(text: str) -> int:
    """Tính độ dài chuỗi ký tự viết hoa liên tiếp dài nhất trong văn bản."""
    if not isinstance(text, str) or not text:
        return 0
    runs = re.findall(r"[A-Z]+", text)
    return max((len(r) for r in runs), default=0)


def extract_handcrafted_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Trích xuất các đặc trưng thủ công bám sát mô tả mục Data:
    - Character frequency: !, $, #, %, uppercase_ratio, capital_run_length_max
    - Sender & Recipient info: sender_suspicious_tld, sender_has_digits, is_automated_recipient
    - Subject & Body structure: subject_length, subject_exclamation_count,
      body_word_count, html_tag_count, url_count
    """
    feats = pd.DataFrame(index=df.index)

    subject_str = df["subject"].fillna("").astype(str)
    body_str = df["body"].fillna("").astype(str)
    sender_str = df["sender"].fillna("").astype(str).str.lower()
    recipient_str = df["recipient"].fillna("").astype(str).str.lower()
    combined_raw = subject_str + " " + body_str

    total_chars = combined_raw.str.len().clip(lower=1)

    # 1. Character frequency features
    feats["char_freq_exclamation"] = combined_raw.str.count(r"!") / total_chars
    feats["char_freq_dollar"] = combined_raw.str.count(r"\$") / total_chars
    feats["char_freq_hash"] = combined_raw.str.count(r"#") / total_chars
    feats["char_freq_percent"] = combined_raw.str.count(r"%") / total_chars

    alpha_chars = combined_raw.str.count(r"[A-Za-z]").clip(lower=1)
    upper_chars = combined_raw.str.count(r"[A-Z]")
    feats["uppercase_ratio"] = upper_chars / alpha_chars
    feats["capital_run_length_max"] = combined_raw.apply(max_capital_run_length)

    # 2. Sender & Recipient information
    feats["sender_suspicious_tld"] = sender_str.str.contains(
        r"\.(xyz|biz|top|info|net)$", regex=True
    ).astype(int)
    feats["sender_has_digits"] = sender_str.apply(
        lambda s: int(len(re.findall(r"\d", s.split("@")[0])) >= 2)
    )
    feats["is_automated_recipient"] = recipient_str.str.contains(
        r"(undisclosed|all-|noreply|support|info@)", regex=True
    ).astype(int)

    # 3. Subject & Body structure
    feats["subject_length"] = subject_str.str.len()
    feats["subject_exclamation_count"] = subject_str.str.count(r"!")
    feats["body_word_count"] = body_str.apply(lambda s: len(re.sub(r"<[^>]+>", " ", s).split()))
    feats["html_tag_count"] = body_str.str.count(r"<[^>]+>")
    feats["url_count"] = combined_raw.str.count(r"http[s]?://|www\.")

    return feats


def build_feature_matrix(
    df: pd.DataFrame,
    tfidf: TfidfVectorizer = None,
    fit: bool = False
) -> tuple[pd.DataFrame, TfidfVectorizer]:
    """Kết hợp đặc trưng thủ công (Handcrafted) và đặc trưng tần suất từ (TF-IDF)."""
    handcrafted = extract_handcrafted_features(df)

    raw_text = (df["subject"].fillna("") + " " + df["body"].fillna("")).apply(clean_email_text)

    if fit:
        tfidf = TfidfVectorizer(
            max_features=80,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=3
        )
        tfidf_matrix = tfidf.fit_transform(raw_text)
    else:
        tfidf_matrix = tfidf.transform(raw_text)

    tfidf_cols = [f"tfidf_{name.replace(' ', '_')}" for name in tfidf.get_feature_names_out()]
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf_cols, index=df.index)

    X = pd.concat([handcrafted, tfidf_df], axis=1)
    return X, tfidf


# ==============================================================================
# HÀM ĐÁNH GIÁ & TRỰC QUAN HÓA
# ==============================================================================

def evaluate_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    cv,
    model_name: str,
    train_time: float,
    precomputed_cv_f1: float = None
) -> dict:
    """Tính toàn bộ các chỉ số đánh giá trên tập Train, Test và Cross-Validation."""
    y_pred_test = model.predict(X_test)
    y_prob_test = model.predict_proba(X_test)[:, 1]
    y_pred_train = model.predict(X_train)

    cv_f1 = (
        precomputed_cv_f1
        if precomputed_cv_f1 is not None
        else cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=1).mean()
    )

    return {
        "Model": model_name,
        "Train_Accuracy": accuracy_score(y_train, y_pred_train),
        "Train_F1": f1_score(y_train, y_pred_train),
        "Accuracy": accuracy_score(y_test, y_pred_test),
        "Precision": precision_score(y_test, y_pred_test),
        "Recall": recall_score(y_test, y_pred_test),
        "F1_Score": f1_score(y_test, y_pred_test),
        "ROC_AUC": roc_auc_score(y_test, y_prob_test),
        "CV_F1_5Fold": cv_f1,
        "Train_Time_Sec": train_time,
    }


def plot_01_data_and_features(df: pd.DataFrame, handcrafted: pd.DataFrame) -> None:
    """Biểu đồ 1: Phân bố nhãn và một số đặc trưng tần suất ký tự / cấu trúc quan trọng."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Subplot 1: Class distribution
    counts = df["label_text"].value_counts()
    colors = ["#2E86AB", "#E84855"]
    bars = axes[0, 0].bar(["Not Spam (0)", "Spam (1)"], [counts["not_spam"], counts["spam"]], color=colors, width=0.55)
    axes[0, 0].set_title("Phân bố nhãn dữ liệu Email (N = 1,200)", fontweight="bold")
    axes[0, 0].set_ylabel("Số lượng email")
    for bar in bars:
        h = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, h + 12, f"{int(h)} ({h/len(df)*100:.1f}%)",
                        ha="center", va="bottom", fontweight="bold")
    axes[0, 0].set_ylim(0, max(counts) * 1.18)

    # Subplot 2: Exclamation & Dollar frequency boxplot
    not_spam_idx = df["label"] == 0
    spam_idx = df["label"] == 1
    data_excl = [
        handcrafted.loc[not_spam_idx, "char_freq_exclamation"] * 100,
        handcrafted.loc[spam_idx, "char_freq_exclamation"] * 100,
    ]
    bp1 = axes[0, 1].boxplot(data_excl, tick_labels=["Not Spam", "Spam"], patch_artist=True, widths=0.45)
    for patch, color in zip(bp1["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[0, 1].set_title("Tần suất ký tự '!' theo lớp (%)", fontweight="bold")
    axes[0, 1].set_ylabel("Tỷ lệ ký tự '!' (%)")

    # Subplot 3: Uppercase ratio
    data_upper = [
        handcrafted.loc[not_spam_idx, "uppercase_ratio"] * 100,
        handcrafted.loc[spam_idx, "uppercase_ratio"] * 100,
    ]
    bp2 = axes[1, 0].boxplot(data_upper, tick_labels=["Not Spam", "Spam"], patch_artist=True, widths=0.45)
    for patch, color in zip(bp2["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[1, 0].set_title("Tỷ lệ chữ IN HOA (Uppercase Ratio %)", fontweight="bold")
    axes[1, 0].set_ylabel("Tỷ lệ chữ in hoa (%)")

    # Subplot 4: Mean comparison of key binary/count features
    compare_cols = ["char_freq_dollar", "sender_suspicious_tld", "sender_has_digits", "url_count"]
    display_names = ["Dollar '$'\n(x100 %)", "Suspicious\nDomain TLD", "Digits in\nSender", "URL Count"]
    ns_means = [
        handcrafted.loc[not_spam_idx, "char_freq_dollar"].mean() * 100,
        handcrafted.loc[not_spam_idx, "sender_suspicious_tld"].mean(),
        handcrafted.loc[not_spam_idx, "sender_has_digits"].mean(),
        handcrafted.loc[not_spam_idx, "url_count"].mean(),
    ]
    sp_means = [
        handcrafted.loc[spam_idx, "char_freq_dollar"].mean() * 100,
        handcrafted.loc[spam_idx, "sender_suspicious_tld"].mean(),
        handcrafted.loc[spam_idx, "sender_has_digits"].mean(),
        handcrafted.loc[spam_idx, "url_count"].mean(),
    ]
    x = np.arange(len(display_names))
    w = 0.35
    axes[1, 1].bar(x - w / 2, ns_means, width=w, label="Not Spam", color="#2E86AB")
    axes[1, 1].bar(x + w / 2, sp_means, width=w, label="Spam", color="#E84855")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(display_names)
    axes[1, 1].set_title("Giá trị trung bình các đặc trưng cấu trúc & Metadata", fontweight="bold")
    axes[1, 1].set_ylabel("Giá trị trung bình")
    axes[1, 1].legend()

    fig.suptitle("PHÂN TÍCH KHÁM PHÁ DỮ LIỆU EMAIL SPAM (EDA)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_data_and_feature_distribution.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_02_decision_tree_structure(dt_model: DecisionTreeClassifier, feature_names: list[str]) -> None:
    """Biểu đồ 2: Trực quan hóa cấu trúc Decision Tree (3 tầng đầu tiên)."""
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        dt_model,
        feature_names=feature_names,
        class_names=["Not Spam", "Spam"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=9,
        proportion=False,
        ax=ax,
    )
    ax.set_title("Cấu trúc Cây Quyết định (Decision Tree - 3 tầng phân nhánh đầu tiên)", fontsize=15, fontweight="bold", pad=16)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_decision_tree_structure.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_03_overfitting_curve(X_train, y_train, X_test, y_test) -> int:
    """Biểu đồ 3: Phân tích Overfitting theo max_depth của Decision Tree (1 -> 20)."""
    depths = list(range(1, 21))
    train_f1s, test_f1s = [], []
    train_accs, test_accs = [], []

    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=42)
        clf.fit(X_train, y_train)
        tr_pred = clf.predict(X_train)
        te_pred = clf.predict(X_test)
        train_f1s.append(f1_score(y_train, tr_pred))
        test_f1s.append(f1_score(y_test, te_pred))
        train_accs.append(accuracy_score(y_train, tr_pred))
        test_accs.append(accuracy_score(y_test, te_pred))

    best_depth = depths[int(np.argmax(test_f1s))]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].plot(depths, train_f1s, "o-", color="#2E86AB", linewidth=2, label="Train F1-Score")
    axes[0].plot(depths, test_f1s, "s-", color="#E84855", linewidth=2, label="Test F1-Score")
    axes[0].axvline(best_depth, color="#2A9D8F", linestyle="--", linewidth=1.8, label=f"Best max_depth = {best_depth}")
    axes[0].set_title("Decision Tree: F1-Score theo độ sâu cây (max_depth)", fontweight="bold")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("F1-Score")
    axes[0].set_xticks(range(1, 21, 2))
    axes[0].legend()

    axes[1].plot(depths, train_accs, "o-", color="#2E86AB", linewidth=2, label="Train Accuracy")
    axes[1].plot(depths, test_accs, "s-", color="#E84855", linewidth=2, label="Test Accuracy")
    axes[1].axvline(best_depth, color="#2A9D8F", linestyle="--", linewidth=1.8, label=f"Best max_depth = {best_depth}")
    axes[1].set_title("Decision Tree: Accuracy theo độ sâu cây (max_depth)", fontweight="bold")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xticks(range(1, 21, 2))
    axes[1].legend()

    fig.suptitle("MINH HỌA HIỆN TƯỢNG OVERFITTING & TÁC DỤNG CỦA CẮT TỈA (PRUNING)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_decision_tree_overfitting_curve.png"), dpi=200, bbox_inches="tight")
    plt.close()
    return best_depth


def plot_04_confusion_matrices(tuned_models: dict, X_test, y_test) -> None:
    """Biểu đồ 4: So sánh Confusion Matrix của 4 mô hình sau Tuning."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.ravel()
    cmaps = ["Blues", "Greens", "Oranges", "Purples"]

    for ax, (name, model), cmap in zip(axes, tuned_models.items(), cmaps):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.set_title(f"{name}\n(F1 = {f1_score(y_test, y_pred):.4f}, Acc = {accuracy_score(y_test, y_pred):.4f})",
                     fontweight="bold", fontsize=11)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Not Spam (0)", "Spam (1)"])
        ax.set_yticklabels(["Not Spam (0)", "Spam (1)"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.grid(False)

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                pct = cm[i, j] / cm.sum() * 100
                ax.text(
                    j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontweight="bold", fontsize=11
                )

    fig.suptitle("SO SÁNH MA TRẬN NHẦM LẪN (CONFUSION MATRIX) TRÊN TẬP TEST", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_confusion_matrices_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_05_roc_and_pr_curves(tuned_models: dict, X_test, y_test) -> None:
    """Biểu đồ 5: Đường cong ROC-AUC và Precision-Recall so sánh các mô hình."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    palette = ["#E63946", "#2A9D8F", "#F4A261", "#457B9D"]

    for (name, model), color in zip(tuned_models.items(), palette):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)
        axes[0].plot(fpr, tpr, color=color, linewidth=2.2, label=f"{name} (AUC = {roc_auc:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        axes[1].plot(rec, prec, color=color, linewidth=2.2, label=f"{name} (AP = {ap:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Baseline (AUC = 0.50)")
    axes[0].set_title("Đường cong ROC (Receiver Operating Characteristic)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    axes[1].set_title("Đường cong Precision-Recall (PR Curve)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")

    fig.suptitle("ĐÁNH GIÁ KHẢ NĂNG PHÂN TÁCH LỚP QUA ĐƯỜNG CONG ROC & PRECISION-RECALL", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_roc_and_pr_curves.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_06_metrics_before_after_tuning(summary_df: pd.DataFrame) -> None:
    """Biểu đồ 6: So sánh các chỉ số đánh giá Trước và Sau Hyperparameter Tuning."""
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    base_df = summary_df[summary_df["Model"].str.contains("(Base)", regex=False)].copy()
    tuned_df = summary_df[summary_df["Model"].str.contains("(Tuned)", regex=False)].copy()

    base_df["Algo"] = base_df["Model"].str.replace(" (Base)", "", regex=False)
    tuned_df["Algo"] = tuned_df["Model"].str.replace(" (Tuned)", "", regex=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

    for ax, sub_df, title in zip(
        axes,
        [base_df, tuned_df],
        ["Trước Hyperparameter Tuning (Base Models)", "Sau Hyperparameter Tuning (Tuned Models)"]
    ):
        algos = sub_df["Algo"].tolist()
        x = np.arange(len(algos))
        width = 0.15
        colors = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]

        for i, (metric, color) in enumerate(zip(metrics, colors)):
            vals = sub_df[metric].values
            bars = ax.bar(x + (i - 2) * width, vals, width=width, label=metric, color=color)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(algos, fontweight="bold", rotation=10)
        ax.set_title(title, fontweight="bold")
        y_min = max(0.50, min(0.75, float(summary_df[metrics].min().min()) - 0.06))
        ax.set_ylim(y_min, 1.13)
        ax.set_ylabel("Score")
        ax.legend(loc="upper center", ncol=5, fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle("SO SÁNH HIỆU NĂNG CÁC THUẬT TOÁN TREE-BASED TRƯỚC VÀ SAU TUNING", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "06_metrics_before_after_tuning.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_07_feature_importance(tuned_models: dict, feature_names: list[str]) -> None:
    """Biểu đồ 7: Top 15 đặc trưng quan trọng nhất của Decision Tree, Random Forest và Gradient Boosting."""
    target_models = [
        ("Decision Tree (Tuned)", "#E63946"),
        ("Random Forest (Tuned)", "#2A9D8F"),
        ("Gradient Boosting (Tuned)", "#457B9D"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    for ax, (m_name, color) in zip(axes, target_models):
        model = tuned_models[m_name]
        importances = pd.Series(model.feature_importances_, index=feature_names)
        top15 = importances.nlargest(15).sort_values(ascending=True)

        ax.barh(top15.index, top15.values, color=color, alpha=0.88)
        ax.set_title(f"Top 15 Feature Importance\n{m_name}", fontweight="bold")
        ax.set_xlabel("Importance Score")
        for idx, val in enumerate(top15.values):
            ax.text(val + 0.003, idx, f"{val:.3f}", va="center", fontsize=8.5)
        ax.set_xlim(0, top15.max() * 1.18)

    fig.suptitle("SO SÁNH MỨC ĐỘ QUAN TRỌNG CỦA CÁC ĐẶC TRƯNG GIỮA 3 THUẬT TOÁN", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_feature_importance_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close()


# ==============================================================================
# BƯỚC 4: HÀM TRIỂN KHAI DỰ ĐOÁN EMAIL MỚI (MODEL DEPLOYMENT)
# ==============================================================================

def classify_new_email(email_dict: dict, artifact_path: str = MODEL_PATH) -> dict:
    """Nạp pipeline đã lưu và dự đoán nhãn cho một email mới."""
    bundle = joblib.load(artifact_path)
    df_new = pd.DataFrame([email_dict])
    X_new, _ = build_feature_matrix(df_new, tfidf=bundle["tfidf"], fit=False)
    X_new = X_new[bundle["feature_columns"]]

    model = bundle["model"]
    pred_label = int(model.predict(X_new)[0])
    spam_prob = float(model.predict_proba(X_new)[0, 1])

    return {
        "prediction": "SPAM" if pred_label == 1 else "NOT SPAM",
        "spam_probability": round(spam_prob, 4),
        "model_used": bundle["model_name"],
    }


# ==============================================================================
# LUỒNG THỰC THI CHÍNH
# ==============================================================================

def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 75)
    print("LAB 2 (NHÓM 11): PHÂN LOẠI EMAIL SPAM BẰNG CÁC THUẬT TOÁN TREE-BASED")
    print("=" * 75)

    # 1. Đọc dữ liệu
    df = pd.read_csv(DATA_PATH)
    print(f"\n[Bước 1] Đã nạp dữ liệu: {df.shape[0]} email, {df.shape[1]} cột.")

    # Trích xuất đặc trưng handcrafted để vẽ EDA (không rò rỉ nhãn)
    handcrafted_all = extract_handcrafted_features(df)
    plot_01_data_and_features(df, handcrafted_all)

    # Chia tập Train / Test (80% / 20%) có Stratified
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["label"]
    )
    y_train = train_df["label"].values
    y_test = test_df["label"].values

    # Fit TF-IDF chỉ trên tập Train để chống Data Leakage
    X_train, tfidf_vectorizer = build_feature_matrix(train_df, fit=True)
    X_test, _ = build_feature_matrix(test_df, tfidf=tfidf_vectorizer, fit=False)
    feature_names = X_train.columns.tolist()

    print(f" - Kích thước tập Train: {X_train.shape} (Spam: {y_train.sum()}, Not Spam: {(1 - y_train).sum()})")
    print(f" - Kích thước tập Test : {X_test.shape} (Spam: {y_test.sum()}, Not Spam: {(1 - y_test).sum()})")
    print(f" - Tổng số đặc trưng   : {len(feature_names)} (14 Handcrafted + {len(feature_names) - 14} TF-IDF)")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    # 2. Huấn luyện Base Models (Trước Tuning)
    print("\n[Bước 2] Huấn luyện các mô hình Base (mặc định)...")
    base_configs = [
        ("Decision Tree (Base)", DecisionTreeClassifier(random_state=42)),
        ("Random Forest (Base)", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)),
        ("Gradient Boosting (Base)", GradientBoostingClassifier(random_state=42)),
        ("XGBoost (Base)", XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1)),
    ]

    base_models = {}
    for name, clf in base_configs:
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        base_models[name] = clf
        res = evaluate_model(clf, X_train, y_train, X_test, y_test, cv, name, elapsed)
        results.append(res)
        print(f"   -> {name:26s} | Train Acc: {res['Train_Accuracy']:.4f} | Test Acc: {res['Accuracy']:.4f} | Test F1: {res['F1_Score']:.4f} | AUC: {res['ROC_AUC']:.4f}")

    # Phân tích đường cong Overfitting cho Decision Tree
    best_depth_curve = plot_03_overfitting_curve(X_train, y_train, X_test, y_test)
    print(f" - Độ sâu tối ưu quan sát được từ đường cong Overfitting: max_depth = {best_depth_curve}")

    # 3. Hyperparameter Tuning (GridSearchCV 5-fold)
    print("\n[Bước 3] Tối ưu hóa siêu tham số (Hyperparameter Tuning với GridSearchCV 5-Fold)...")
    tuning_grids = [
        (
            "Decision Tree (Tuned)",
            DecisionTreeClassifier(random_state=42),
            {
                "criterion": ["gini", "entropy"],
                "max_depth": [4, 6, 8, 10],
                "min_samples_leaf": [2, 5],
                "ccp_alpha": [0.0, 0.003],
            },
        ),
        (
            "Random Forest (Tuned)",
            RandomForestClassifier(random_state=42, n_jobs=1),
            {
                "n_estimators": [100, 200],
                "max_depth": [8, 12, None],
                "min_samples_split": [2, 5],
                "max_features": ["sqrt"],
            },
        ),
        (
            "Gradient Boosting (Tuned)",
            GradientBoostingClassifier(random_state=42),
            {
                "n_estimators": [100, 150],
                "learning_rate": [0.05, 0.1],
                "max_depth": [2, 3, 4],
                "subsample": [0.8, 1.0],
            },
        ),
        (
            "XGBoost (Tuned)",
            XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1),
            {
                "n_estimators": [100, 150],
                "learning_rate": [0.05, 0.1],
                "max_depth": [3, 4],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8],
            },
        ),
    ]

    tuned_models = {}
    best_params_log = {}
    for name, estimator, param_grid in tuning_grids:
        t0 = time.perf_counter()
        grid = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        best_clf = grid.best_estimator_
        tuned_models[name] = best_clf
        best_params_log[name] = grid.best_params_

        res = evaluate_model(
            best_clf, X_train, y_train, X_test, y_test, cv, name, elapsed,
            precomputed_cv_f1=float(grid.best_score_)
        )
        results.append(res)
        print(f"   -> {name:26s} | Test Acc: {res['Accuracy']:.4f} | Test F1: {res['F1_Score']:.4f} | AUC: {res['ROC_AUC']:.4f}")
        print(f"      Best Params: {grid.best_params_}")

    # Lưu bảng tổng hợp CSV
    summary_df = pd.DataFrame(results)
    summary_csv_path = os.path.join(OUTPUT_DIR, "model_evaluation_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8")
    print(f"\n - Đã lưu bảng tổng hợp kết quả tại: {summary_csv_path}")

    # Trực quan hóa các biểu đồ còn lại
    plot_02_decision_tree_structure(tuned_models["Decision Tree (Tuned)"], feature_names)
    plot_04_confusion_matrices(tuned_models, X_test, y_test)
    plot_05_roc_and_pr_curves(tuned_models, X_test, y_test)
    plot_06_metrics_before_after_tuning(summary_df)
    plot_07_feature_importance(tuned_models, feature_names)
    print(f" - Đã tạo đầy đủ 7 biểu đồ trong thư mục: {OUTPUT_DIR}")

    # Chọn mô hình tốt nhất dựa trên F1-Score tập Test (ưu tiên ROC_AUC nếu bằng nhau)
    tuned_only = summary_df[summary_df["Model"].str.contains("(Tuned)", regex=False)]
    best_row = tuned_only.sort_values(by=["F1_Score", "ROC_AUC"], ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_model = tuned_models[best_model_name]

    print(f"\n - Mô hình xuất sắc nhất: {best_model_name} (Test F1 = {best_row['F1_Score']:.4f}, ROC-AUC = {best_row['ROC_AUC']:.4f})")
    print("\n[Chi tiết Classification Report của mô hình tốt nhất trên tập Test]")
    print(classification_report(y_test, best_model.predict(X_test), target_names=["Not Spam (0)", "Spam (1)"]))

    # 4. Model Deployment: Đóng gói và lưu mô hình tốt nhất
    bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "tfidf": tfidf_vectorizer,
        "feature_columns": feature_names,
        "best_params": best_params_log[best_model_name],
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"[Bước 4] Đã lưu mô hình triển khai tại: {MODEL_PATH}")

    # Kiểm thử dự đoán 4 email mới
    sample_emails = [
        {
            "title": "Email 1 (Spam cổ điển - trúng thưởng)",
            "sender": "winner777@free-prize-winner.xyz",
            "recipient": "nhom11@university.edu",
            "subject": "CONGRATULATIONS!!! You won $10,000 CASH PRIZE!!",
            "body": "<html><body>ACT NOW!! Click http://claim-prize.xyz/win to claim your FREE $10,000 BONUS today!!!</body></html>",
        },
        {
            "title": "Email 2 (Spam tinh vi - giả mạo bảo mật)",
            "sender": "security-admin24@urgent-verify-account.net",
            "recipient": "thinh.nguyen@university.edu",
            "subject": "Urgent: Verify your account credentials within 24 hours",
            "body": "Dear user, unusual login detected. Please click http://verify-login-portal.net/auth to confirm your password or your account will be suspended.",
        },
        {
            "title": "Email 3 (Not Spam - Công việc/Học tập)",
            "sender": "minh.tran@university.edu",
            "recipient": "nhom11@university.edu",
            "subject": "Lab 2 Machine Learning report draft and meeting schedule",
            "body": "Hi team, please review the attached Lab 2 report and Decision Tree evaluation table before our meeting tomorrow at 9 AM.",
        },
        {
            "title": "Email 4 (Not Spam - Hóa đơn/Thông báo hợp lệ có $ và !)",
            "sender": "billing@university.edu",
            "recipient": "nhom11@university.edu",
            "subject": "Official tuition fee statement ($340.75) - Receipt!",
            "body": "<p>Dear student, your payment of $340.75 was processed successfully. Log into your official university portal for the PDF receipt.</p>",
        },
    ]

    print("\n[Kiểm thử Triển khai trên 4 Email mới chưa từng thấy]")
    for item in sample_emails:
        pred = classify_new_email(item, MODEL_PATH)
        print(f" - {item['title']}")
        print(f"   -> Dự đoán: {pred['prediction']} (Xác suất Spam = {pred['spam_probability']:.2%}) [Model: {pred['model_used']}]")


if __name__ == "__main__":
    main()
