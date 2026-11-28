# DS5020 Naive Bayes Spam Classifier

DS5020 Final Group Project: a Naive Bayes spam classifier built from counts. Every step is derived by hand, implemented from scratch with NumPy, and checked against scikit-learn.

**Team:** Debaswini Moharana, Keertana Srinivasan  
**Course:** DS5020 Introduction to Linear Algebra and Probability for Data Science, Fall 2026 (Dr. Fatema Nafa)  
**Dataset:** SMS Spam Collection (UCI Machine Learning Repository)

## Project overview

We classify SMS messages as **ham** or **spam** with a Multinomial Naive Bayes classifier. The project follows the course rule that the math leads: each method is derived in the Overleaf report, implemented in Python with NumPy only, and verified numerically on a tiny example solved with exact fractions, on simulated data (where the true answer is known) and on the real data.

Key results derived in the reports:

1. The Naive Bayes posterior from Bayes' theorem and conditional independence.
2. Maximum-likelihood estimates of the word probabilities (Lagrange multiplier).
3. Laplace smoothing and why zero counts break the classifier.
4. Logarithms and the linear decision rule.
5. Precision and recall as conditional probabilities.
6. The token-pair expectation used to test conditional independence on real data.

## Main results

| Check | Result |
|---|---|
| Small worked example vs exact fractions | differences ≤ 1.1 × 10⁻¹⁶; posterior 1728/3059 |
| Simulation: estimates vs true parameters | within 3 standard errors; error shrinks like 1/√n (log–log slope −0.504) |
| Simulation and real data vs scikit-learn `MultinomialNB` | 100% of predictions agree; log-probabilities differ only at rounding level |
| Real SMS test set (1,032 messages) | accuracy 97.97%, precision 95.73%, recall 87.50% |
| Assumption checks | conditional independence and equal message length do not hold exactly on real data |

## Repository structure

```
README.md                 this file
requirements.txt          Python packages
.gitignore
iteration2/               math foundation: data analysis and simulation check
    README.md
    src/data_analysis.ipynb
    figures/
    docs/                 Iteration 2 report and project plan
iteration3/               small worked example, from-scratch implementation, verification
    README.md
    src/
        methods.py            the classifier: one function per algorithm step (NumPy only)
        simulate.py           simulation model with known true parameters
        small_example.py      5-message example with exact fractions; underflow demo
        check_simulation.py   comparison with the truth and with scikit-learn; stress test
        run_real.py           real SMS data: cleaning, evaluation, assumption checks
    figures/
    docs/                 Iteration 3 report and project plan
```

## 1. Set up the environment

You need **Python 3.10 or newer**. We recommend a virtual environment so the packages do not affect other projects.

**Windows (PowerShell)**
```
cd DS5020-Naive-Bayes-Spam-Classifier
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**
```
cd DS5020-Naive-Bayes-Spam-Classifier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs `numpy`, `pandas`, `matplotlib`, `scipy`, `scikit-learn` and `notebook`. The classifier itself uses NumPy only; SciPy and scikit-learn are used only to check our results. The `.venv/` folder is ignored by Git.

## 2. Get the data

The raw data is not stored in this repository.

1. Download the SMS Spam Collection from the UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
2. Unzip it and copy the file `SMSSpamCollection` (no file extension) into the `data/` folder of each iteration you want to run:
   - `iteration2/data/SMSSpamCollection`
   - `iteration3/data/SMSSpamCollection`

The file has 5,574 messages (4,827 ham, 747 spam), one per line, as `label<TAB>message`.

## 3. Reproduce the results

All random steps use fixed seeds (0 for the simulation and the train/test split, 1000 for the stress test), so every run gives the same numbers.

**Iteration 3 (main results).** From inside the `iteration3/` folder:

```
cd iteration3
python src/small_example.py
python src/check_simulation.py
python src/run_real.py
```

| Script | What it reproduces | Expected key output |
|---|---|---|
| `small_example.py` | Worked example (Math Q1) and underflow (Math Q2) | `Pr(spam | x) = 1728/3059`; product becomes 0 after 162 factors |
| `check_simulation.py` | Simulation test, error against n, stress test; saves both figures to `iteration3/figures/` | 100% agreement with `MultinomialNB`; fitted slope −0.504 |
| `run_real.py` | Cleaning, library comparison (Q3), confusion matrix (Q4), assumption checks (Q5) | 5,574 → 5,160 messages; accuracy 0.979651; precision 0.9573; recall 0.8750 |

The last digits of the library differences (around 10⁻¹³) can vary slightly between computers; this is floating-point rounding.

**Iteration 2.** Start Jupyter and open the notebook:

```
cd iteration2/src
jupyter notebook data_analysis.ipynb
```

Then choose **Kernel → Restart & Run All**. It reads `../data/SMSSpamCollection` and saves its figures to `iteration2/figures/`.

## Team roles

| Member | Role |
|---|---|
| Debaswini Moharana | Math lead; project leader for Iteration 2 |
| Keertana Srinivasan | Data analysis and implementation lead; project leader for Iteration 3 |

Each member owns part of the math and part of the code, and the other member checks it. The owner and checker of every task are listed in the project plan in each iteration's `docs/` folder.
