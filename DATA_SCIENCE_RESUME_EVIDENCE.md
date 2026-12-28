# Data Science & Machine Learning Resume Evidence — AI-SCAM

**Candidate:** Cherukuri Yogini  
**Program:** B.Tech Computer Science (Software Product Engineering), Kalasalingam Academy of Research and Education (Kalvium)  
**Project:** AI-SCAM (ScamInvestigation AI) — Hybrid Cybersecurity, Data Science, ML & Generative AI Platform  

---

## 🔗 Verified Project Links

- **GitHub Repository:** https://github.com/cherukuriyogini/AI-SCAM
- **Executed Jupyter Notebook:** [notebooks/sms_spam_analysis.ipynb](https://github.com/cherukuriyogini/AI-SCAM/blob/main/notebooks/sms_spam_analysis.ipynb)
- **Live Web Application:** https://ai-scam-nu.vercel.app/
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)

---

## 📊 Verified Experimental Metrics (Zero Fabrication)

All figures below match `reports/metrics.json`, `backend/ml/reports/experiment_summary.json`, `frontend/public/ml-report.json`, and `notebooks/sms_spam_analysis.ipynb` (`random_seed = 42`).

| Metric / Attribute | Measured Value |
| :--- | :--- |
| **Dataset Source** | UCI SMS Spam Collection (Almeida & Hidalgo, 2011; DOI `10.24432/C5CC84`) |
| **Raw → Cleaned Records** | **5,574** raw → **415** normalized duplicates removed (`0` missing/empty/conflicting) → **5,159** unique messages (**4,517** ham = `87.56%`, **642** spam = `12.44%`, imbalance **`7.04:1`**) |
| **Features** | **9** engineered lexical/structural features + TF-IDF `(1, 2)` n-grams inside `FeatureUnion` (`7,019` combined features in calibration fold) |
| **Train / Test Split** | 80:20 stratified — **4,127** training (`3,613` ham, `514` spam) / **1,032** held-out test (`904` ham, `128` spam) |
| **Statistical Validation (Training)** | Length diff `+95.5` chars (95% CI `[93.0, 98.5]`, Mann-Whitney `U = 1,616,097`, `p = 5.81e-163`, `r = 0.7405`, Cohen's `d = 1.2339`); Currency `Chi² = 1,159.44`, `p = 3.98e-254`, `Phi = 0.530`, `OR = 92.97`; URL `Phi = 0.391`, `OR = 94.34` |
| **Original Baseline Winner (`linear_svm`, TF-IDF only)** | CV F1 = **0.9405** | Test F1 = **0.9516**, Accuracy = **98.84%**, Precision = **98.33%**, Recall = **92.19%**, ROC-AUC = **0.9952**, PR-AUC = **0.9822** |
| **Upgraded Winner (`tuned_linear_svm_combined`)** | CV F1 = **0.9465** | Test F1 = **0.9677**, Accuracy = **99.22%**, Balanced Accuracy = **96.88%**, Precision = **100.00%**, Recall = **93.75%**, ROC-AUC = **0.9976**, PR-AUC = **0.9912**, Brier = **0.0066** |
| **Majority-Class Baseline (`DummyClassifier`)** | Test Accuracy = **87.60%**, Balanced Accuracy = **50.00%**, F1 = **0.0000** |
| **Confusion Matrix (Upgraded)** | `[[904, 0], [8, 120]]` (FPR = **0.00%**, FNR = **6.25%**) |
| **Automated Test Coverage** | Backend `pytest`: **11 passed, 87% total coverage** (`ml/features.py` 100%, `ml/inference.py` 93%, `routes/ml.py` 92%) · Frontend `vitest`: **7 passed** |

---

## ✍️ Four Quantified, Evidence-Based Resume Bullet Points

1. **Cleaned and analyzed the UCI SMS Spam Collection (5,574 raw → 5,159 unique records; 415 duplicates removed)** using Pandas, NumPy, SciPy, Matplotlib, and Seaborn, confirming significant spam-vs-ham differences via Mann-Whitney U (`+95.5` char median diff, `p = 5.81e-163`, `d = 1.23`) and Chi-square association tests (`has_currency`: `Phi = 0.530`, `OR = 92.97`).
2. **Engineered leak-free Scikit-learn `Pipeline` + `FeatureUnion` models with preprocessing nested inside `CalibratedClassifierCV(cv=3)`**, running hyperparameter tuning, feature ablations (`TF-IDF`, `numerical`, `combined`), class-weighting comparisons, and OOF threshold tuning strictly on 5-fold stratified training CV (`n = 4,127`).
3. **Improved held-out SMS spam F1-score from `0.0000` (majority baseline) and `0.9516` (TF-IDF SVM) to `0.9677` (`99.22%` accuracy, `96.88%` balanced accuracy, `100.00%` precision, `93.75%` recall, `0.9976` ROC-AUC, `0.9912` PR-AUC, `0.0066` Brier score)** on `1,032` test messages (`0` FP, `8` FN).
4. **Shipped full-stack production readiness across FastAPI, React, Docker, and GitHub Actions CI**, adding ephemeral CSV batch prediction (`/api/ml/batch-predict`), linear n-gram prediction explanations, session-scoped SQLite privacy (`X-Session-ID`), input-derived offline fallbacks, `pytest` (**87% coverage**), `vitest`, and Playwright E2E tests.
