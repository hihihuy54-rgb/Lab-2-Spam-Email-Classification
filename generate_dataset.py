"""
Script khởi tạo bộ dữ liệu Email Spam thực tế cho bài thực hành LAB 2 (Nhóm 11).
Thiết kế tổ hợp đa mệnh đề + hàm điểm tiềm ẩn (Latent Log-Odds Spam Score) gồm:
- Tín hiệu cộng tính đa biến (từ khóa spam, từ khóa công việc/học thuật, ký tự !, $, %, #,
  chữ viết hoa, thẻ HTML, URL, domain TLD, chữ số trong địa chỉ gửi).
- Các số hạng tương tác phi tuyến (Interaction terms) giữa từ khóa và metadata.
- Nhiễu Gaussian ~ N(0, 0.85^2) để mô phỏng tính bất định biên trong thực tế,
  giúp phân hóa rõ năng lực giữa Decision Tree, Random Forest và Gradient Boosting/XGBoost.
"""

import os
import re
import random
import numpy as np
import pandas as pd


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


# Kho mệnh đề và từ vựng phong phú cho quá trình ghép email động
WORK_SUBJECT_TOPICS = [
    "Project meeting schedule", "Lab 2 dataset and report review",
    "Research proposal deadline", "Weekly sprint progress update",
    "Lecture slides and feedback", "Architecture design review",
    "Department budget approval", "Internship seminar invitation",
    "Course syllabus update", "Quarterly evaluation summary"
]

PROMO_SUBJECT_TOPICS = [
    "Exclusive bonus reward", "Limited time cash offer",
    "Special prize announcement", "Guaranteed investment profit",
    "Instant pre-approved loan", "Mega clearance discount",
    "VIP membership voucher", "Crypto profit alert",
    "Free gift confirmation", "Urgent account verification"
]

NEUTRAL_SUBJECT_SUFFIXES = [
    "for next week", "for Group 11", "please review", "update",
    "confirm today", "important notice", "details inside", "action needed"
]

GREETINGS = [
    "Hi team,", "Dear student,", "Hello,", "Dear user,", "Good morning,",
    "Hi everyone,", "Attention member,", "Greetings,"
]

WORK_CLAUSES = [
    "please find the attached project report for our Thursday meeting",
    "remember the assignment deadline is next Monday afternoon",
    "the lecture slides and evaluation notebook are ready for review",
    "let us schedule a 30-minute discussion on model generalization",
    "please check the updated research timeline and syllabus notes",
    "we reviewed the invoice and approved the department budget",
    "thank you for sending the clean dataset and summary table",
    "our weekly engineering sprint review starts at 9 AM in room 302",
    "kindly submit your feedback before finalizing the thesis draft",
    "official receipts are available inside your student portal"
]

OVERLAP_CLAUSES = [
    "enjoy a 20% academic discount on cloud computing credits",
    "register early for our free data science webinar this weekend",
    "your monthly account statement requires timely confirmation",
    "urgent reminder to update your billing profile before Friday",
    "check the attached invoice link for subscription renewal details",
    "claim your complimentary conference pass using your campus email",
    "review the security notice regarding a recent portal login",
    "we offer flexible installment options for semester tuition fees"
]

SPAM_CLAUSES = [
    "claim your guaranteed cash prize without any purchase required",
    "earn passive crypto profit every single day with zero risk",
    "click now to unlock your exclusive bonus reward before midnight",
    "you have been selected as a lucky winner of a huge cash jackpot",
    "apply in 5 minutes for an instant pre-approved loan with bad credit ok",
    "verify your password and credit card details to avoid suspension",
    "unbelievable discount deal up to 90% off expires tonight",
    "submit your bank verification form today to receive the unclaimed refund",
    "act immediately to claim your free voucher coupon and VIP gift",
    "turn a small deposit into massive weekly returns with our secret bot"
]

CLOSINGS = [
    "Best regards, Academic Office.", "Thanks, Project Coordinator.",
    "Please reply if you have questions.", "Hurry up before this offer expires!",
    "Click the link below immediately!", "Do not miss this limited chance!",
    "Automated system notification.", "Cheers, Support Team."
]

LEGIT_DOMAINS = [
    "university.edu", "company.com", "techcorp.vn", "partner.org",
    "research-lab.edu", "gmail.com", "outlook.com", "finance-dept.org"
]

SUSPICIOUS_DOMAINS = [
    "free-prize-winner.xyz", "lucky-bonus247.biz", "fast-cash-now.top",
    "promo-deals88.info", "urgent-verify-account.net", "global-rewards.xyz",
    "crypto-profit-club.biz", "secure-update-mail.net"
]

SENDERS_CLEAN = [
    "anh.nguyen", "minh.tran", "linh.le", "david.smith", "sarah.jones",
    "billing", "academic.office", "research.team", "support", "noreply"
]

SENDERS_NOISY = [
    "winner777", "prize88", "claim247", "promo99", "admin104",
    "verify24", "rewards365", "invest55", "loan123", "alert909"
]

RECIPIENTS = [
    "nhom11@university.edu", "student.group@university.edu", "team-ml@company.com",
    "thinh.nguyen@university.edu", "staff@techcorp.vn",
    "undisclosed-recipients@mail.net", "all-members@partner.org", "support@company.com"
]

SPAM_KEYWORDS = {
    "free", "winner", "prize", "cash", "bonus", "guaranteed", "loan",
    "investment", "crypto", "profit", "discount", "voucher", "jackpot",
    "click", "urgent", "verify", "suspended", "password", "credit", "refund",
    "claim", "hurry", "expires", "unlimited", "offer"
}

WORK_KEYWORDS = {
    "meeting", "report", "project", "schedule", "deadline", "lecture",
    "research", "review", "assignment", "thesis", "syllabus", "sprint",
    "department", "academic", "dataset", "notebook", "tuition", "campus"
}


def compose_one_email() -> dict:
    """Tạo một email ngẫu nhiên đa dạng cấu trúc và tính điểm tiềm ẩn (Latent Score)."""
    # Chọn phong cách nền (archetype) nhưng trộn chéo nhiều yếu tố để không tách tuyến tính đơn giản
    archetype = np.random.choice(
        ["pure_work", "mixed_legit", "subtle_phish", "aggressive_spam"],
        p=[0.36, 0.24, 0.20, 0.20]
    )

    recipient = random.choice(RECIPIENTS)

    if archetype == "pure_work":
        sender_user = random.choice(SENDERS_CLEAN)
        sender_dom = random.choice(LEGIT_DOMAINS)
        subj_base = random.choice(WORK_SUBJECT_TOPICS) + " " + random.choice(NEUTRAL_SUBJECT_SUFFIXES)
        clauses = random.sample(WORK_CLAUSES, k=2)
        if random.random() < 0.25:
            clauses.append(random.choice(OVERLAP_CLAUSES))
        p_excl, p_dollar, p_upper, p_html, p_url = 0.10, 0.12, 0.05, 0.18, 0.15

    elif archetype == "mixed_legit":
        # Email hợp lệ nhưng chứa các đặc trưng gây nhiễu (bản tin, hóa đơn, khuyến mãi hợp pháp)
        sender_user = random.choice(SENDERS_CLEAN + SENDERS_NOISY[:3])
        sender_dom = random.choice(LEGIT_DOMAINS + ["newsletter.net", "alerts-portal.info"])
        topic_pool = WORK_SUBJECT_TOPICS + PROMO_SUBJECT_TOPICS[:4]
        subj_base = random.choice(topic_pool) + " - " + random.choice(NEUTRAL_SUBJECT_SUFFIXES)
        clauses = [random.choice(WORK_CLAUSES), random.choice(OVERLAP_CLAUSES)]
        if random.random() < 0.30:
            clauses.append(random.choice(SPAM_CLAUSES[:3]))
        p_excl, p_dollar, p_upper, p_html, p_url = 0.35, 0.40, 0.12, 0.55, 0.45

    elif archetype == "subtle_phish":
        # Spam giả mạo tinh vi: ít dấu !, dùng ngôn từ công việc + khẩn cấp + URL/domain đáng ngờ
        sender_user = random.choice(SENDERS_NOISY + ["security", "billing-support", "hr-verify"])
        sender_dom = random.choice(SUSPICIOUS_DOMAINS + ["gmail.com", "outlook.com"])
        subj_base = random.choice(PROMO_SUBJECT_TOPICS[-4:] + ["Account payment discrepancy", "Security verification notice"])
        clauses = [random.choice(OVERLAP_CLAUSES), random.choice(SPAM_CLAUSES[4:8])]
        if random.random() < 0.35:
            clauses.append(random.choice(WORK_CLAUSES[:4]))
        p_excl, p_dollar, p_upper, p_html, p_url = 0.20, 0.25, 0.10, 0.55, 0.70

    else:  # aggressive_spam
        sender_user = random.choice(SENDERS_NOISY)
        sender_dom = random.choice(SUSPICIOUS_DOMAINS + ["mail-promo.net"])
        subj_base = random.choice(PROMO_SUBJECT_TOPICS)
        clauses = random.sample(SPAM_CLAUSES, k=2)
        if random.random() < 0.30:
            clauses.append(random.choice(OVERLAP_CLAUSES))
        p_excl, p_dollar, p_upper, p_html, p_url = 0.75, 0.70, 0.55, 0.65, 0.75

    sender = f"{sender_user}@{sender_dom}"

    # Chèn các ký tự đặc biệt, số tiền, phần trăm, URL, thẻ HTML ngẫu nhiên
    subject = subj_base
    if random.random() < p_dollar:
        amt = random.choice(["$50", "$120", "$500", "$1,000", "$5,000"])
        subject += f" ({amt})"
    if random.random() < p_excl:
        subject += random.choice(["!", "!!", "!!!"])
    if random.random() < p_upper * 0.6:
        words = subject.split()
        idx_up = random.sample(range(len(words)), k=max(1, len(words) // 2))
        for idx in idx_up:
            words[idx] = words[idx].upper()
        subject = " ".join(words)

    body_parts = [random.choice(GREETINGS)] + clauses
    if random.random() < p_dollar:
        body_parts.append(f"Amount value: {random.choice(['$45.50', '$250', '$1,500', '$10,000'])}.")
    if random.random() < p_excl * 0.8:
        body_parts.append(f"Save {random.choice(['15%', '50%', '90%'])} today!")
    if random.random() < p_url:
        if sender_dom in LEGIT_DOMAINS and random.random() < 0.7:
            body_parts.append(f"Reference portal: https://portal.{sender_dom}/doc/{random.randint(10, 99)}")
        else:
            body_parts.append(f"Link: http://track-{random.randint(10, 99)}.{random.choice(['xyz', 'net', 'info', 'biz'])}/go")

    body_parts.append(random.choice(CLOSINGS))
    body = " ".join(body_parts)

    if random.random() < p_upper:
        words = body.split()
        k_up = min(len(words), random.randint(2, 6))
        for idx in random.sample(range(len(words)), k=k_up):
            if words[idx].isalpha():
                words[idx] = words[idx].upper()
        body = " ".join(words)

    if random.random() < p_excl:
        body = body.replace(".", random.choice(["!", "!!"]), 1) + random.choice(["!", "!!"])

    if random.random() < p_html:
        tag_style = random.choice([
            f"<html><body><p>{body}</p></body></html>",
            f"<div><b>Notice:</b> {body} <br><a href='http://link.example.net'>Details</a></div>",
            f"<p><font color='red'>{body}</font></p><hr><small>ID #{random.randint(100,999)}</small>"
        ])
        body = tag_style

    # Tính Latent Log-Odds Spam Score dựa trên nhiều đặc trưng + tương tác phi tuyến
    combined = (subject + " " + body).lower()
    clean_words = set(re.findall(r"[a-z]+", re.sub(r"<[^>]+>", " ", combined)))

    n_spam_kw = len(clean_words & SPAM_KEYWORDS)
    n_work_kw = len(clean_words & WORK_KEYWORDS)

    has_susp_tld = int(bool(re.search(r"\.(xyz|biz|top|info|net)$", sender_dom)))
    has_legit_edu_org = int(bool(re.search(r"\.(edu|org|vn)$", sender_dom)))
    sender_digits = int(len(re.findall(r"\d", sender_user)) >= 2)
    n_excl = (subject + " " + body).count("!")
    n_dollar = (subject + " " + body).count("$")
    n_url = len(re.findall(r"http[s]?://", subject + " " + body))
    n_html = len(re.findall(r"<[^>]+>", body))
    alpha_cnt = max(1, sum(c.isalpha() for c in (subject + " " + body)))
    upper_ratio = sum(c.isupper() for c in (subject + " " + body)) / alpha_cnt

    # Hàm điểm cộng tính + số hạng tương tác phi tuyến
    score = (
        -0.95
        + 0.62 * min(n_spam_kw, 6)
        - 0.72 * min(n_work_kw, 5)
        + 1.35 * has_susp_tld
        - 0.85 * has_legit_edu_org
        + 0.85 * sender_digits
        + 0.32 * min(n_excl, 5)
        + 0.45 * min(n_dollar, 3)
        + 0.75 * min(n_url, 2)
        + 0.18 * min(n_html, 4)
        + 2.40 * min(upper_ratio, 0.5)
    )

    # Tương tác phi tuyến 1: (từ khóa bảo mật/khẩn cấp) * (domain đáng ngờ hoặc có URL lạ)
    if ({"urgent", "verify", "password", "suspended"} & clean_words) and (has_susp_tld or n_url > 0):
        score += 1.55

    # Tương tác phi tuyến 2: Email tài chính/học thuật hợp lệ (có từ khóa work + domain uy tín dù có $ hoặc !)
    if has_legit_edu_org and n_work_kw >= 2:
        score -= 1.15

    # Tương tác phi tuyến 3: Chữ IN HOA cao đi kèm nhiều dấu chấm than và từ khóa spam
    if upper_ratio > 0.18 and n_excl >= 2 and n_spam_kw >= 2:
        score += 1.10

    return {
        "sender": sender,
        "recipient": recipient,
        "subject": subject,
        "body": body,
        "latent_score": score,
    }


def main() -> None:
    set_seed(42)

    n_samples = 1200
    raw_records = [compose_one_email() for _ in range(n_samples)]

    # Cộng nhiễu Gaussian N(0, 0.85^2) và chọn ngưỡng để đạt tỷ lệ ~60% Not Spam / ~40% Spam
    scores = np.array([r["latent_score"] for r in raw_records])
    noisy_scores = scores + np.random.normal(loc=0.0, scale=0.85, size=n_samples)
    threshold = np.percentile(noisy_scores, 60.0)

    final_records = []
    for i, (rec, ns) in enumerate(zip(raw_records, noisy_scores), start=1):
        label = int(ns > threshold)
        final_records.append({
            "email_id": f"EMAIL_{i:04d}",
            "sender": rec["sender"],
            "recipient": rec["recipient"],
            "subject": rec["subject"],
            "body": rec["body"],
            "label": label,
            "label_text": "spam" if label == 1 else "not_spam",
        })

    df = pd.DataFrame(final_records)

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "spam_emails.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Đã tạo thành công bộ dữ liệu: {output_path}")
    print(f"Tổng số mẫu: {len(df)} | Số cột: {df.shape[1]}")
    print("Phân bố nhãn:")
    print(df["label_text"].value_counts())
    print(f"Kiểm tra giá trị thiếu (NaN): {df.isna().sum().sum()}")


if __name__ == "__main__":
    main()
