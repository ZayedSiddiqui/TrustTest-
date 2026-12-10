# TrustTest — Trustworthy Evaluation with Cross-Validation

**Course:** B.Tech CSE (2026–30) — Programming Fundamentals with Python  
**Institution:** ITM Skills University — School of Future Tech  
**Case Study:** No. 58 (Module XI | Intermediate)  
**Student:** Zayed Siddiqui | **Roll No:** 150096726189 | **Cohort:** TimCook  

---

## 1. Problem Statement
A student claims **97% accuracy** on one single train-test split while a friend gets **89%** using the exact same model and dataset. **TrustTest** demonstrates how much accuracy varies across 20 different random splits and proves why **5-fold cross-validation** provides a fairer, more dependable evaluation metric.

## 2. Project Files
* `trust_test.py` — Complete Python script running 20 random splits, 5-fold cross-validation, summary statistics, and histogram plotting.
* `TrustTest_Submission_Report.pdf` — Formal academic report containing all five deliverables (Code & Histogram, Summary Table, Documentation, Test Report, and Analytical Note).
* `accuracy_histogram.png` — Generated histogram comparing the spread of 20 random splits against the 5-fold cross-validation mean.
* `requirements.txt` — Required Python libraries.

## 3. How to Run the Project

### Option A: Local Terminal / VS Code
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the script:
   ```bash
   python trust_test.py
   ```

### Option B: Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and create a new notebook.
2. Paste the contents of `trust_test.py` into a code cell and press **Shift + Enter** (NumPy, Matplotlib, and Scikit-learn come pre-installed).

## 4. Key Experimental Results
| Evaluation Method | Minimum (%) | Maximum (%) | Mean (%) | Std Deviation (%) |
| :--- | :---: | :---: | :---: | :---: |
| **20 Random Splits (70:30)** | 86.67% | 97.78% | 94.89% | 2.99% |
| **5-Fold Cross-Validation** | 90.0% | 100.0% | 95.33% | 3.4% |

**Conclusion:** Report the **5-Fold Cross-Validation Mean ± Standard Deviation (95.33% ± 3.4%)** rather than a single lucky split score.
