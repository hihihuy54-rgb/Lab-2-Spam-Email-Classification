# LAB 2 — Nhóm 11: Thuật toán Phân loại dựa trên Cây (Tree-based Classification Algorithms)

Bài thực hành hoàn chỉnh môn **Máy học (Machine Learning)** về các thuật toán phân loại dựa trên cây quyết định (**Decision Trees**, **Random Forest**, và **Gradient Boosting Machines: GBM & XGBoost**), áp dụng trên bài toán **Phân loại Email Spam (Classifying Spam Emails)**.

---

## Cấu trúc Thư mục Dự án

```text
Lab2_Nhom11/
├── data/
│   └── spam_emails.csv                          # Bộ dữ liệu 1,200 email (sender, recipient, subject, body, label)
├── models/
│   └── best_spam_tree_pipeline.pkl              # Mô hình tốt nhất đã huấn luyện kèm TF-IDF Vectorizer
├── outputs/
│   ├── 01_data_and_feature_distribution.png     # Biểu đồ phân tích khám phá dữ liệu (EDA)
│   ├── 02_decision_tree_structure.png           # Trực quan hóa 3 tầng đầu của Decision Tree
│   ├── 03_decision_tree_overfitting_curve.png   # Đường cong Overfitting theo max_depth (1 -> 20)
│   ├── 04_confusion_matrices_comparison.png     # Ma trận nhầm lẫn của 4 mô hình sau Tuning
│   ├── 05_roc_and_pr_curves.png                 # Đường cong ROC-AUC và Precision-Recall
│   ├── 06_metrics_before_after_tuning.png       # So sánh hiệu năng Trước và Sau Hyperparameter Tuning
│   ├── 07_feature_importance_comparison.png     # Top 15 đặc trưng quan trọng nhất của 3 thuật toán
│   └── model_evaluation_summary.csv             # Bảng tổng hợp các chỉ số đánh giá định lượng
├── generate_dataset.py                          # Script khởi tạo bộ dữ liệu email đa dạng
├── lab2_spam_classification_trees.py            # Script thực thi toàn bộ Workflow 4 bước + xuất biểu đồ & model
├── build_notebook.py                            # Script sinh và thực thi sẵn Jupyter Notebook
├── Lab2_Tree_Based_Classification_Nhom11.ipynb  # Jupyter Notebook bài giảng + thực hành (đã kèm sẵn output)
├── LAB2_GiaoTrinh_BaoCao_Nhom11.md              # Giáo trình lý thuyết & Báo cáo thực hành LAB 2 chi tiết
└── README.md                                    # Tài liệu hướng dẫn này
```

---

## Yêu cầu Môi trường

- Python `>= 3.10`
- Các thư viện: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `matplotlib`, `joblib`

---

## Hướng dẫn Thực thi

1. **Khởi tạo bộ dữ liệu Email Spam (1,200 mẫu):**
   ```bash
   python generate_dataset.py
   ```
2. **Chạy toàn bộ pipeline huấn luyện, tối ưu siêu tham số (`GridSearchCV`), đánh giá & lưu mô hình:**
   ```bash
   python lab2_spam_classification_trees.py
   ```
3. **Mở xem bài giảng & thực hành tương tác trong Jupyter Notebook:**
   Mở trực tiếp file `Lab2_Tree_Based_Classification_Nhom11.ipynb` bằng VS Code, JupyterLab hoặc Google Colab (tất cả output và biểu đồ đã được thực thi và nhúng sẵn; bạn cũng có thể chọn *Run All* để tái tạo lại toàn bộ).
   Nếu muốn tạo lại notebook từ script:
   ```bash
   python build_notebook.py
   ```
4. **Đọc tài liệu Giáo trình & Báo cáo hoàn chỉnh:**
   Xem file `LAB2_GiaoTrinh_BaoCao_Nhom11.md`.
