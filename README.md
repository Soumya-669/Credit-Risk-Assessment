<div align="center">

# 💳 Credit Risk Assessment · Credit Ledger

### Predict loan default risk in seconds, powered by XGBoost and served with FastAPI

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-EC6B23?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2.2-150458?style=for-the-badge&logo=pandas&logoColor=white)

<br>

<img src="docs/result.png" alt="Credit Ledger result screen showing a Low Risk verdict" width="620">

</div>

---

## ✨ Overview

**Credit Ledger** is an underwriting desk for consumer loan applications. Enter a loan applicant's details and the app returns a **default probability**, a **High Risk / Low Risk** verdict, and the decision threshold used, all through a clean web interface backed by a REST API.

The model is an **XGBoost classifier inside a scikit-learn pipeline**, with probability calibration (`CalibratedClassifierCV`) so the scores can be read as realistic probabilities rather than raw model outputs.

> ⚠️ Figures are model estimates, not a lending decision. Built for learning and demonstration.

## 📸 Screenshots

<div align="center">

| 1 · Applicant details | 2 · Loan request & credit file |
|:---:|:---:|
| <img src="docs/form-applicant.png" alt="Applicant section of the form" width="400"> | <img src="docs/form-loan.png" alt="Loan request and credit bureau sections" width="400"> |

<br>

**3 · Risk verdict**

<img src="docs/result.png" alt="Default probability, decision threshold and Low Risk verdict" width="520">

</div>

## 🚀 Features

| | Feature |
|---|---|
| 🎯 | Calibrated default probabilities from an XGBoost model |
| ⚖️ | Tuned decision threshold for a High Risk / Low Risk verdict |
| ⚡ | Fast REST API built with FastAPI and validated with Pydantic |
| 🖥️ | Simple, responsive front end served from the same app |
| 📓 | Full training workflow in a Jupyter notebook |
| ☁️ | Render deployment config included |

## 🧰 Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic
- **ML:** XGBoost, scikit-learn, Pandas, Joblib
- **Frontend:** HTML, CSS, JavaScript

## 📁 Project Structure

```
.
├── main.py                  # FastAPI app and prediction endpoint
├── Credit_Risk.ipynb        # Data exploration and model training
├── credit_risk_model.pkl    # Trained, calibrated model
├── best_threshold.pkl       # Tuned decision threshold
├── credit_risk_dataset.csv  # Training data
├── static/                  # Front end (index.html, script.js, style.css)
├── requirements.txt         # Pinned dependencies
├── render.yaml              # Render deployment config
└── runtime.txt              # Python version for deployment
```

## ⚙️ Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/Soumya-669/Credit-Risk-Assessment.git
cd Credit-Risk-Assessment
```

**2. Create a virtual environment and install dependencies**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1      # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

**3. Run the app**

```bash
uvicorn main:app --reload
```

Open **http://127.0.0.1:8000** for the web app, or **http://127.0.0.1:8000/docs** for the interactive API docs.

## 🔌 API

### `POST /predict`

**Request**

```json
{
  "person_age": 30,
  "person_income": 600000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "A",
  "loan_amnt": 100000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}
```

**Response**

```json
{
  "default_probability": 0.017,
  "default_prediction": 0,
  "threshold": 0.695,
  "Result": "Low Risk"
}
```

*(Values from the sample application in the screenshots: a 1.7% default probability against a 69.5% threshold gives Low Risk.)*

## 📥 Input Fields

| Field | Description |
|---|---|
| `person_age` | Applicant age in years |
| `person_income` | Annual income |
| `person_home_ownership` | Home ownership status (e.g. RENT, OWN, MORTGAGE) |
| `person_emp_length` | Employment length in years |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Loan grade (A to G) |
| `loan_amnt` | Loan amount requested |
| `loan_int_rate` | Interest rate (%) |
| `loan_percent_income` | Loan amount as a fraction of income |
| `cb_person_default_on_file` | Prior default on credit file (Y / N) |
| `cb_person_cred_hist_length` | Credit history length in years |

## 🔧 Compatibility Note

`main.py` includes a `safe_predict_proba` helper. The saved model was pickled with a different XGBoost / scikit-learn combination than the one pinned here, and the standard `predict_proba` call fails the scikit-learn classifier check. The helper runs the preprocessing steps manually, predicts with the raw XGBoost booster, and applies the calibrators.

To remove the workaround, retrain the model in your own environment with `Credit_Risk.ipynb`, save it again with `joblib`, and switch back to the standard `predict_proba` call.

## ☁️ Deployment

The repo includes `render.yaml` and `runtime.txt` for deploying on [Render](https://render.com). Connect the repository, and Render builds from `requirements.txt` and starts the Uvicorn server.

## 🙌 Acknowledgements

Based on the original project: **[add link to the original repository and author here]**.
Dataset: Credit Risk Dataset (`credit_risk_dataset.csv`).

## 👤 Author

**Soumya Ray** · [@Soumya-669](https://github.com/Soumya-669)

---

<div align="center">

⭐ If you found this useful, consider giving the repo a star!

</div>
