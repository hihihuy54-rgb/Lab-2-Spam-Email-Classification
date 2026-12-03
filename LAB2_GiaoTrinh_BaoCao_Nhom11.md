# BÀI THỰC HÀNH LAB 2 — NHÓM 11
# CLASSIFICATION ALGORITHMS (TREE-BASED): DECISION TREES, RANDOM FOREST & GRADIENT BOOSTING MACHINES

**Học phần:** Máy học (Machine Learning)  
**Chủ đề:** Thuật toán Phân loại dựa trên Cây (**Tree-based Classification Algorithms**)  
**Bài toán thực hành:** Phân loại Email Spam (*Classifying Spam Emails*)  
**Ngôn ngữ & Công cụ:** Python, `scikit-learn`, `xgboost`, `pandas`, `numpy`, `matplotlib`, `joblib`

---

## MỤC LỤC
1. [Đặt vấn đề & Dữ liệu (Problem & Data)](#1-đặt-vấn-đề--dữ-liệu-problem--data)
2. [Phương pháp Phân loại dựa trên Cây (Classification Approach: Tree-based)](#2-phương-pháp-phân-loại-dựa-trên-cây-classification-approach-tree-based)
3. [Quy trình Thực hiện 4 Bước (Workflow)](#3-quy-trình-thực-hiện-4-bước-workflow)
4. [Kết quả Thực nghiệm & Phân tích Chuyên sâu](#4-kết-quả-thực-nghiệm--phân-tích-chuyên-sâu)
5. [Các Khía cạnh Bổ sung (Additional Considerations)](#5-các-khía-cạnh-bổ-sung-additional-considerations)
6. [Ứng dụng Thực tế (Real-world Applications)](#6-ứng-dụng-thực-tế-real-world-applications)
7. [Phương pháp Thu thập Dữ liệu & Các Yếu tố Đánh giá (Data Collection & Factors)](#7-phương-pháp-thu-thập-dữ-liệu--các-yếu-tố-đánh-giá-data-collection--factors)
8. [Bài tập & Câu hỏi Thảo luận (Review Questions)](#8-bài-tập--câu-hỏi-thảo-luận-review-questions)

---

## 1. Đặt vấn đề & Dữ liệu (Problem & Data)

### 1.1. Bài toán (Problem)
Cho trước một tập dữ liệu gồm các bức thư điện tử (emails), nhiệm vụ của mô hình Máy học là học tự động các đặc trưng phân biệt để xác định mỗi email thuộc lớp **`spam` (1 — thư rác/lừa đảo)** hay **`not_spam` (0 — thư hợp lệ/ham)**. Đây là bài toán **Phân loại Nhị phân (Binary Classification)** kinh điển trong lĩnh vực Xử lý Ngôn ngữ Tự nhiên (NLP) kết hợp Khai phá Dữ liệu Dạng bảng (Tabular Metadata).

### 1.2. Dữ liệu (Data)
Bộ dữ liệu thực nghiệm của Nhóm 11 ([data/spam_emails.csv](file:///d:/Lab2_Nhom11/data/spam_emails.csv), khởi tạo bởi [generate_dataset.py](file:///d:/Lab2_Nhom11/generate_dataset.py)) gồm **1,200 mẫu email** (720 `not_spam` chiếm 60.0%, 480 `spam` chiếm 40.0%, không có giá trị khuyết thiếu). Mỗi email được biểu diễn bởi các trường thông tin bám sát cấu trúc chuẩn:
- **Word frequency:** Tần suất xuất hiện của các từ khóa và cụm từ quan trọng trong email (ví dụ: *free, winner, cash, urgent, verify, claim* so với *meeting, report, project, deadline, lecture*).
- **Character frequency:** Tần suất của các ký tự đặc biệt như dấu chấm than (`!`), ký hiệu tiền tệ (`$`), dấu thăng (`#`), phần trăm (`%`), cùng tỷ lệ chữ viết IN HOA (`uppercase_ratio`) và chuỗi viết hoa liên tiếp dài nhất (`capital_run_length_max`).
- **Sender information:** Địa chỉ email người gửi (`sender`), cho phép trích xuất đuôi miền đáng ngờ (`.xyz`, `.biz`, `.top`, `.info`, `.net`) và mật độ chữ số trong tên tài khoản gửi.
- **Recipient information:** Địa chỉ người nhận (`recipient`), giúp nhận diện các thư gửi hàng loạt hoặc hộp thư tự động (`undisclosed`, `all-`, `noreply`).
- **Subject line:** Văn bản tiêu đề email (`subject`), độ dài tiêu đề và số dấu chấm than trong tiêu đề.
- **Email body:** Nội dung văn bản chi tiết của email (`body`), số lượng thẻ HTML (`html_tag_count`), số lượng liên kết (`url_count`) và số lượng từ.

> **Đặc điểm thiết kế thực tế của bộ dữ liệu:** Bên cạnh các email công việc và thư rác rõ ràng, bộ dữ liệu chủ động đưa vào các trường hợp giao thoa biên (*borderline/overlap*), như bản tin hội thảo/hóa đơn học phí hợp lệ có chứa HTML, dấu `$`, `!` hoặc email lừa đảo giả mạo (spear-phishing) dùng văn phong trang trọng ít dấu `!`. Điều này phản ánh đúng độ phức tạp phi tuyến trong thực tế và giúp phân tách rõ năng lực của cây đơn lẻ so với các mô hình Ensemble.

---

## 2. Phương pháp Phân loại dựa trên Cây (Classification Approach: Tree-based)

### 2.1. Decision Trees (Cây quyết định)
**Decision Tree** xây dựng một cấu trúc phân cấp dạng cây gồm **Root Node** (nút gốc), các **Internal Decision Nodes** (nút quyết định kiểm tra điều kiện $x_j \le t$) và **Leaf Nodes** (nút lá gán nhãn dự đoán). Thuật toán **CART** (sử dụng trong `scikit-learn`) xây dựng cây theo chiến lược tham lam từ trên xuống (*Top-Down Greedy Induction*) bằng cách tối đa hóa độ giảm hỗn loạn (**Impurity Reduction**) tại mỗi phép chia:

- **Entropy:**
  $$H(S) = -\sum_{k=1}^{C} p_k \log_2(p_k)$$
- **Information Gain (ID3 / C4.5):**
  $$IG(S, A) = H(S) - \sum_{v \in \text{Values}(A)} \frac{|S_v|}{|S|} H(S_v)$$
- **Gini Impurity (CART):**
  $$\text{Gini}(S) = 1 - \sum_{k=1}^{C} p_k^2$$

**Ưu & Nhược điểm:** Dễ diễn giải, không cần chuẩn hóa dữ liệu (feature scaling), tự động bắt được tương tác phi tuyến; nhưng cực kỳ dễ bị **Overfitting (High Variance)** nếu để cây mọc quá sâu mà không cắt tỉa (**Pre-pruning** qua `max_depth`, `min_samples_leaf` hoặc **Post-pruning** qua Cost-Complexity Pruning $R_\alpha(T) = R(T) + \alpha |T|$).

### 2.2. Random Forest (Rừng ngẫu nhiên — Bagging Ensemble)
**Random Forest** là một phương pháp **Ensemble Learning** kết hợp $B$ cây quyết định độc lập thông qua hai lớp ngẫu nhiên:
1. **Bootstrap Aggregating (Bagging):** Mỗi cây được huấn luyện trên một tập mẫu bootstrap (lấy mẫu ngẫu nhiên có hoàn lại kích thước $N$).
2. **Random Subspace (Feature Bagging):** Tại mỗi nút chia nhánh, chỉ xem xét một tập con ngẫu nhiên gồm $m = \lfloor\sqrt{p}\rfloor$ đặc trưng thay vì toàn bộ $p$ đặc trưng.

Nhờ làm giảm tương quan cặp $\rho$ giữa các cây, phương sai của tổ hợp giảm theo công thức:
$$\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b(x)\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$
Do đó, **Random Forest giảm mạnh Variance**, chống Overfitting rất hiệu quả và ít nhạy cảm với nhiễu hơn cây đơn lẻ.

### 2.3. Gradient Boosting Machines (GBM & XGBoost — Boosting Ensemble)
Trái với Random Forest huấn luyện song song các cây sâu, **Gradient Boosting Machines** xây dựng tuần tự $M$ cây nông (**Weak Learners**, thường `max_depth` = 2–5). Tại mỗi bước $m$, cây mới $h_m(x)$ được huấn luyện để xấp xỉ **phần dư giả (Pseudo-residuals)** — chính là gradient âm của hàm mất mát:
$$r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F(x)=F_{m-1}(x)} = y_i - \hat{p}_i^{(m-1)}$$
Mô hình được cập nhật theo dạng cộng tính kèm hệ số co (**Learning Rate / Shrinkage** $\eta \in (0, 1]$):
$$F_m(x) = F_{m-1}(x) + \eta \cdot \gamma_m h_m(x)$$
**XGBoost** (Extreme Gradient Boosting) nâng cấp GBM truyền thống nhờ khai triển Taylor bậc hai (dùng cả Gradient và Hessian), chuẩn hóa cây $\Omega(f) = \gamma T + \frac{1}{2}\lambda\sum w_j^2$, lấy mẫu cột (`colsample_bytree`) và tính toán song song tối ưu trên cấu trúc dữ liệu dạng cột.

### 2.4. Bảng So sánh Tổng hợp 3 Họ Thuật toán

| Đặc điểm | Decision Tree (CART) | Random Forest | Gradient Boosting / XGBoost |
| :--- | :--- | :--- | :--- |
| **Chiến lược kết hợp** | Một cây đơn lẻ | **Bagging** (song song nhiều cây sâu) | **Boosting** (tuần tự nhiều cây nông) |
| **Tác động Bias / Variance** | Low Bias – High Variance | **Giảm Variance** mạnh | **Giảm Bias** & kiểm soát Variance |
| **Độ nhạy với Overfitting** | Rất cao nếu không cắt tỉa | Thấp (nhờ trung bình hóa + feature subsampling) | Trung bình (cần kiểm soát `learning_rate`, `max_depth`, `subsample`) |
| **Siêu tham số cốt lõi** | `max_depth`, `min_samples_leaf`, `ccp_alpha` | `n_estimators`, `max_depth`, `max_features` | `n_estimators`, `learning_rate`, `max_depth`, `subsample` |
| **Khả năng diễn giải** | Cao nhất (đọc trực tiếp luật rẽ nhánh) | Thông qua Feature Importance / SHAP | Thông qua Feature Importance / SHAP |

---

## 3. Quy trình Thực hiện 4 Bước (Workflow)

Toàn bộ mã nguồn thực nghiệm được cài đặt trong [lab2_spam_classification_trees.py](file:///d:/Lab2_Nhom11/lab2_spam_classification_trees.py) và notebook tương tác [Lab2_Tree_Based_Classification_Nhom11.ipynb](file:///d:/Lab2_Nhom11/Lab2_Tree_Based_Classification_Nhom11.ipynb):

1. **Bước 1 — Tiền xử lý Dữ liệu (Data Preprocessing):**
   - Hàm `clean_email_text()` loại bỏ thẻ HTML bằng biểu thức chính quy (`<[^>]+>`), chuẩn hóa URL, loại bỏ dấu câu, chuyển về chữ thường và lọc bỏ *English stop words*.
   - Hàm `extract_handcrafted_features()` trích xuất **14 đặc trưng** về tần suất ký tự (`!`, `$`, `#`, `%`, `uppercase_ratio`, `capital_run_length_max`), thông tin người gửi/nhận (`sender_suspicious_tld`, `sender_has_digits`, `is_automated_recipient`) và cấu trúc văn bản (`subject_length`, `subject_exclamation_count`, `body_word_count`, `html_tag_count`, `url_count`).
   - Chia tập dữ liệu theo tỷ lệ **80% Train (960 mẫu: 384 Spam, 576 Not Spam)** và **20% Test (240 mẫu: 96 Spam, 144 Not Spam)** bằng `train_test_split(..., stratify=df["label"], random_state=42)`.
   - Fit `TfidfVectorizer(max_features=80, stop_words="english", ngram_range=(1, 2), min_df=3)` **duy nhất trên tập Train** để tránh rò rỉ dữ liệu (*Data Leakage*), kết hợp tạo thành ma trận **94 đặc trưng**.

2. **Bước 2 — Huấn luyện Mô hình (Model Training):**
   - Huấn luyện 4 mô hình cơ sở (Base Models): `Decision Tree`, `Random Forest`, `Gradient Boosting`, `XGBoost`.
   - Khảo sát đường cong hiệu năng Train vs Test của Decision Tree khi `max_depth` biến thiên từ `1` đến `20` để quan sát trực diện hiện tượng Overfitting.

3. **Bước 3 — Tối ưu hóa & Đánh giá Mô hình (Hyperparameter Tuning & Model Evaluation):**
   - Thực hiện `GridSearchCV` với `StratifiedKFold(n_splits=5)` (tối ưu theo `F1-Score`) để tìm cấu hình tốt nhất cho từng thuật toán.
   - Đánh giá toàn diện bằng `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `5-Fold CV F1`, `Confusion Matrix`, `ROC Curve` và `Precision-Recall Curve`.

4. **Bước 4 — Triển khai Mô hình (Model Deployment):**
   - Đóng gói mô hình xuất sắc nhất kèm `TfidfVectorizer` và danh sách cột đặc trưng thành file [models/best_spam_tree_pipeline.pkl](file:///d:/Lab2_Nhom11/models/best_spam_tree_pipeline.pkl) qua `joblib`.
   - Cài đặt hàm `classify_new_email()` để phân loại trực tiếp các email mới chưa từng thấy.

---

## 4. Kết quả Thực nghiệm & Phân tích Chuyên sâu

### 4.1. Phân tích Khám phá Dữ liệu (EDA)
![Phân tích khám phá dữ liệu Email Spam](file:///d:/Lab2_Nhom11/outputs/01_data_and_feature_distribution.png)

Biểu đồ [01_data_and_feature_distribution.png](file:///d:/Lab2_Nhom11/outputs/01_data_and_feature_distribution.png) cho thấy tỷ lệ lớp cân đối hợp lý (**60.0% Not Spam** – **40.0% Spam**). Các email Spam có xu hướng sở hữu mật độ ký tự `!`, `$`, tỷ lệ chữ IN HOA, đuôi miền đáng ngờ (`sender_suspicious_tld`), chữ số trong tên người gửi và số URL cao hơn hẳn so với Not Spam, nhưng vẫn tồn tại vùng chồng lấn rõ rệt (nhiều điểm ngoại lai ở lớp Not Spam).

### 4.2. Hiện tượng Overfitting & Cấu trúc Decision Tree
![Đường cong Overfitting của Decision Tree](file:///d:/Lab2_Nhom11/outputs/03_decision_tree_overfitting_curve.png)

![Cấu trúc 3 tầng đầu của Decision Tree](file:///d:/Lab2_Nhom11/outputs/02_decision_tree_structure.png)

- Trên đồ thị [03_decision_tree_overfitting_curve.png](file:///d:/Lab2_Nhom11/outputs/03_decision_tree_overfitting_curve.png), khi `max_depth` tăng từ 3 lên 13+, `Train Accuracy` tiến chạm mốc **1.0000** trong khi `Test Accuracy` và `Test F1` đạt đỉnh sớm tại **`max_depth = 3`** rồi suy giảm dần xuống mức **0.8875 / 0.8601** do cây học thuộc nhiễu.
- Sau khi tối ưu siêu tham số cắt tỉa (`{'ccp_alpha': 0.003, 'criterion': 'gini', 'max_depth': 4, 'min_samples_leaf': 2}`), hình [02_decision_tree_structure.png](file:///d:/Lab2_Nhom11/outputs/02_decision_tree_structure.png) minh họa cây quyết định gọn gàng với nút gốc chia theo `sender_suspicious_tld <= 0.5`, tiếp theo là `subject_length` và các từ khóa TF-IDF (`tfidf_token`, `tfidf_value`, `tfidf_review`, `tfidf_cash`, `tfidf_claim`, `tfidf_project`).

### 4.3. Bảng Tổng hợp So sánh Hiệu năng Định lượng (Trước & Sau Tuning)
Số liệu trích xuất trực tiếp từ [outputs/model_evaluation_summary.csv](file:///d:/Lab2_Nhom11/outputs/model_evaluation_summary.csv):

| Mô hình | Train Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV F1 | Thời gian (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (Base) | 1.0000 | 0.8875 | 0.8557 | 0.8646 | 0.8601 | 0.8837 | 0.8740 | 0.03 |
| Random Forest (Base) | 1.0000 | 0.9208 | 0.9140 | 0.8854 | 0.8995 | 0.9768 | 0.8989 | 0.41 |
| Gradient Boosting (Base) | 0.9979 | **0.9292** | **0.9247** | **0.8958** | **0.9101** | 0.9748 | 0.8954 | 0.80 |
| XGBoost (Base) | 1.0000 | 0.9250 | 0.9149 | **0.8958** | 0.9053 | 0.9813 | 0.9102 | 1.04 |
| **Decision Tree (Tuned)** | 0.9500 | 0.9000 | 0.9000 | 0.8438 | 0.8710 | 0.9318 | 0.8910 | 5.43 |
| **Random Forest (Tuned)** | 0.9885 | 0.9167 | 0.9043 | 0.8854 | 0.8947 | 0.9763 | 0.9125 | 32.71 |
| **Gradient Boosting (Tuned)** | 1.0000 | 0.9125 | 0.8947 | 0.8854 | 0.8901 | 0.9765 | 0.9145 | 117.62 |
| **XGBoost (Tuned)** | 1.0000 | **0.9250** | **0.9239** | **0.8854** | **0.9043** | **0.9842** | **0.9255** | 36.73 |

![So sánh hiệu năng trước và sau Tuning](file:///d:/Lab2_Nhom11/outputs/06_metrics_before_after_tuning.png)

**Nhận xét học thuật quan trọng từ bảng kết quả:**
1. **Hiệu quả của Ensemble so với Single Tree:** Ở cả trạng thái Base và Tuned, ba mô hình Ensemble (`Random Forest`, `Gradient Boosting`, `XGBoost`) đều vượt trội rõ rệt so với `Decision Tree` đơn lẻ cả về `Test Accuracy` (91.25%–92.92% so với 88.75%–90.00%), `ROC-AUC` (0.9748–0.9842 so với 0.8837–0.9318) và độ ổn định trên `5-Fold CV F1`.
2. **Tác động của Hyperparameter Tuning:**
   - Với `Decision Tree`, cắt tỉa (`max_depth=4`, `min_samples_leaf=2`, `ccp_alpha=0.003`) làm giảm `Train Acc` từ 1.0000 xuống 0.9500 nhưng giúp `Test Acc` tăng lên **0.9000**, `ROC-AUC` tăng mạnh từ **0.8837 → 0.9318**, và `CV F1` tăng từ **0.8740 → 0.8910**.
   - Với các mô hình Ensemble, Tuning theo `5-Fold CV` cải thiện đồng loạt điểm kiểm chứng chéo: `Random Forest` (**0.8989 → 0.9125**), `Gradient Boosting` (**0.8954 → 0.9145**), và **`XGBoost (Tuned)` đạt đỉnh toàn bảng với `CV F1 = 0.9255`, `Test F1 = 0.9043`, `ROC-AUC = 0.9842`**.

### 4.4. Ma trận Nhầm lẫn, Đường cong ROC-PR & Feature Importance

![Ma trận nhầm lẫn của 4 mô hình](file:///d:/Lab2_Nhom11/outputs/04_confusion_matrices_comparison.png)

![Đường cong ROC và Precision-Recall](file:///d:/Lab2_Nhom11/outputs/05_roc_and_pr_curves.png)

- Quan sát [04_confusion_matrices_comparison.png](file:///d:/Lab2_Nhom11/outputs/04_confusion_matrices_comparison.png): **`XGBoost (Tuned)`** đạt tỷ lệ nhầm lẫn thấp nhất trên tập Test (chỉ 7 False Positives và 11 False Negatives trên 240 email; `Precision = 92.39%`, `Recall = 88.54%`).
- Trên đồ thị [05_roc_and_pr_curves.png](file:///d:/Lab2_Nhom11/outputs/05_roc_and_pr_curves.png), đường cong ROC và Precision-Recall của `XGBoost (Tuned)` (`AUC = 0.9842`, `AP = 0.9788`) bao trùm lên trên đường cong của `Decision Tree (Tuned)` (`AUC = 0.9318`, `AP = 0.8749`), chứng tỏ khả năng xếp hạng xác suất vượt trội trên mọi ngưỡng phân loại.

![So sánh Feature Importance giữa 3 thuật toán](file:///d:/Lab2_Nhom11/outputs/07_feature_importance_comparison.png)

- Biểu đồ [07_feature_importance_comparison.png](file:///d:/Lab2_Nhom11/outputs/07_feature_importance_comparison.png) minh họa sự khác biệt cơ chế cốt lõi: `Decision Tree` dồn tới **0.793** trọng số vào một biến duy nhất (`sender_suspicious_tld`), trong khi `Random Forest` nhờ *Feature Subsampling* phân tán trọng số cân bằng hơn cho `sender_suspicious_tld` (0.180), `subject_length` (0.130), `sender_has_digits` (0.121), `tfidf_link_url` (0.044), `char_freq_exclamation` (0.035)... giúp mô hình ít bị phụ thuộc vào một tín hiệu đơn lẻ.

### 4.5. Kết quả Kiểm thử Triển khai trên Email Mới (`XGBoost Tuned`)
Khi nạp [models/best_spam_tree_pipeline.pkl](file:///d:/Lab2_Nhom11/models/best_spam_tree_pipeline.pkl) và chạy dự đoán trên 4 email kiểm thử:
1. **Email 1 (Spam cổ điển — trúng thưởng):** `SPAM` (Xác suất Spam = **99.62%**).
2. **Email 2 (Spam tinh vi — giả mạo bảo mật):** `NOT SPAM` (Xác suất Spam = **13.31%**).  
   > *Phân tích sư phạm:* Đây là ví dụ **False Negative** rất giá trị về mặt thực tiễn. Do Email 2 sử dụng tiêu đề dài chuẩn công việc (`57` ký tự), không có `!` hay `$` và không chứa thẻ HTML, mô hình tại ngưỡng mặc định $\tau = 0.50$ đánh giá thận trọng. Trong môi trường sản phẩm bảo mật chống Phishing, kỹ sư Máy học cần **giảm ngưỡng quyết định** ($\tau < 0.50$) hoặc tăng cường dữ liệu huấn luyện thuộc nhóm giả mạo tinh vi để nâng **Recall**.
3. **Email 3 (Not Spam — Công việc/Học tập):** `NOT SPAM` (Xác suất Spam = **0.02%**).
4. **Email 4 (Not Spam — Hóa đơn học phí hợp lệ có `$340.75` và `!`):** `NOT SPAM` (Xác suất Spam = **0.10%**), chứng minh mô hình đã học được tương tác phi tuyến phân biệt email tài chính hợp lệ (`billing@university.edu`, `tuition`, `receipt`, `portal`) với thư rác.

---

## 5. Các Khía cạnh Bổ sung (Additional Considerations)

1. **Feature Engineering (Kỹ thuật Đặc trưng):** Kết hợp đặc trưng thống kê văn bản (TF-IDF unigram/bigram) với đặc trưng miền nghiệp vụ (tần suất ký tự đặc biệt, tỷ lệ in hoa, HTML, URL, thông tin domain người gửi) là yếu tố quyết định giúp mô hình Tree-based phát huy sức mạnh vượt trội so với việc chỉ dùng văn bản thuần túy.
2. **Hyperparameter Tuning (Tối ưu Siêu tham số):** Việc dò tìm hệ thống qua `GridSearchCV` với Cross-Validation giúp tìm điểm cân bằng **Bias–Variance Tradeoff** tối ưu (`max_depth`, `ccp_alpha`, `learning_rate`, `subsample`, `colsample_bytree`).
3. **Ensemble Methods (Phương pháp Tổ hợp):** Thực nghiệm khẳng định việc kết hợp nhiều cây thông qua **Bagging** (Random Forest) và **Boosting** (Gradient Boosting, XGBoost) cải thiện rõ rệt khả năng tổng quát hóa và độ bền vững trên dữ liệu chưa thấy.

---

## 6. Ứng dụng Thực tế (Real-world Applications)

- **Email filtering:** Tự động lọc thư rác và phát hiện email lừa đảo (phishing) bảo vệ hộp thư người dùng.
- **Sentiment analysis:** Phân loại cảm xúc (tích cực, tiêu cực, trung tính) trên đánh giá sản phẩm và mạng xã hội.
- **Fraud detection:** Nhận diện giao dịch ngân hàng bất thường và gian lận thẻ tín dụng (lĩnh vực thế mạnh hàng đầu của Random Forest và XGBoost).
- **Medical diagnosis:** Hỗ trợ chẩn đoán sớm bệnh lý dựa trên triệu chứng lâm sàng và xét nghiệm y khoa.

---

## 7. Phương pháp Thu thập Dữ liệu & Các Yếu tố Đánh giá (Data Collection & Factors)

### 7.1. Năm cách tiếp cận thu thập dữ liệu phân loại Email Spam
1. **Public Datasets (Bộ dữ liệu công khai):**
   - *UCI Machine Learning Repository:* Kho dữ liệu chuẩn mực, nổi bật với **Enron Email Dataset** (và bộ **Spambase**).
   - *SpamAssassin:* Phần mềm lọc spam mã nguồn mở cung cấp kho ngữ liệu spam và non-spam phục vụ huấn luyện/kiểm thử.
   - *Kaggle:* Nguồn dữ liệu phong phú từ các cuộc thi Khoa học dữ liệu về phân loại email.
2. **Web Scraping (Thu thập từ Web):** Thu thập từ kho lưu trữ mailing lists (Google Groups, Yahoo Groups...) hoặc tài khoản email công khai khi được cấp phép, phải tuân thủ điều khoản dịch vụ và chuẩn mực đạo đức.
3. **Email Generation Tools (Công cụ sinh dữ liệu):** Dùng công cụ tạo spam tổng hợp để bổ sung tập mẫu, nhưng cần thận trọng vì dữ liệu sinh nhân tạo có thể chưa phản ánh đủ tính đa dạng của spam thực tế.
4. **Crowdsourcing (Gán nhãn cộng đồng):** Sử dụng các nền tảng như *Amazon Mechanical Turk* để thuê người gán nhãn thủ công quy mô lớn với chi phí hợp lý.
5. **Personal Data (Dữ liệu cá nhân/nội bộ):** Tận dụng kho email sẵn có nếu đã nhận được sự đồng thuận hợp pháp của chủ sở hữu và tuân thủ nghiêm ngặt quy định bảo vệ quyền riêng tư.

### 7.2. Bốn yếu tố cốt lõi cần cân nhắc khi tải/thu thập dữ liệu
- **Size (Kích thước):** Đủ lớn để huấn luyện các mô hình tổ hợp ổn định, hạn chế hiện tượng Overfitting.
- **Quality (Chất lượng):** Dữ liệu phải sạch sẽ, nhất quán, không nhiễu nặng và nhãn gán chính xác.
- **Diversity (Tính đa dạng):** Bao quát đa dạng thể loại spam và thư hợp lệ để mô hình tổng quát hóa tốt trên dữ liệu mới.
- **Relevance (Tính liên quan):** Phù hợp đúng với bài toán mục tiêu và ngữ cảnh ngành nghề/lĩnh vực triển khai.

---

## 8. Bài tập & Câu hỏi Thảo luận (Review Questions)

1. **Câu 1:** *Giải thích vì sao `Decision Tree (Base)` đạt `Train Accuracy = 100%` nhưng `Test Accuracy = 88.75%`, còn sau cắt tỉa (`Decision Tree Tuned`) thì `Train Accuracy` giảm xuống `95.00%` nhưng `Test Accuracy` tăng lên `90.00%` và `ROC-AUC` tăng từ `0.8837` lên `0.9318`?*  
   **Đáp án gợi ý:** Cây không giới hạn độ sâu khớp hoàn toàn cả nhiễu trên tập Train (High Variance / Overfitting). Giới hạn `max_depth=4`, `min_samples_leaf=2` và `ccp_alpha=0.003` loại bỏ các nhánh khớp nhiễu, cải thiện đáng kể khả năng tổng quát hóa.
2. **Câu 2:** *Tại sao `Random Forest` làm giảm tương quan giữa các cây trong rừng so với Bagging thuần túy?*  
   **Đáp án gợi ý:** Ngoài việc lấy mẫu Bootstrap trên tập dữ liệu, Random Forest chỉ cho phép xét ngẫu nhiên $m = \sqrt{p}$ đặc trưng tại mỗi nút phân tách (`max_features='sqrt'`), buộc các cây không dồn hết vào một vài đặc trưng quá mạnh như `sender_suspicious_tld`.
3. **Câu 3:** *So sánh mục tiêu giảm lỗi cốt lõi của Random Forest và Gradient Boosting Machines (GBM/XGBoost).*  
   **Đáp án gợi ý:** Random Forest chủ yếu giảm **Variance** bằng cách lấy trung bình nhiều cây sâu độc lập. Gradient Boosting tuần tự xây dựng các cây nông học phần dư gradient (pseudo-residuals), giúp giảm đồng thời **Bias** và kiểm soát **Variance** thông qua `learning_rate`, `subsample` và chính quy hóa (trong XGBoost).
4. **Câu 4:** *Dựa vào tình huống False Negative của Email 2 (13.31%), hãy đề xuất giải pháp kỹ thuật để nâng cao khả năng phát hiện email giả mạo (Phishing) trong thực tế.*  
   **Đáp án gợi ý:** (a) Điều chỉnh ngưỡng phân loại $\tau$ thấp hơn `0.50` hoặc sử dụng trọng số lớp (`scale_pos_weight` / `class_weight`) để tối ưu **Recall**; (b) Thu thập bổ sung mẫu email spear-phishing văn phong trang trọng vào tập huấn luyện; (c) Bổ sung đặc trưng bảo mật email như kiểm tra xác thực SPF/DKIM/DMARC hoặc đối chiếu sự khác biệt giữa tên hiển thị và tên miền thật.
