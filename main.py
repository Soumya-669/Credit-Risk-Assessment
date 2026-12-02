from fastapi import FastAPI
from pydantic import BaseModel
import xgboost as xgb
import numpy as np
import pandas as pd
import joblib
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ml_model = {}  # {"model": "credit_risk_model.pkl"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_model['model'] = joblib.load('credit_risk_model.pkl')
    ml_model['threshold'] = joblib.load('best_threshold.pkl')

    yield

    ml_model.clear()


app = FastAPI(lifespan=lifespan)


def safe_predict_proba(calibrated_model, X):
    """Bypass sklearn's tag checks: run preprocessing manually, predict with
    the raw XGBoost booster, then apply each fold's calibrator and average."""
    probs = []
    for cc in calibrated_model.calibrated_classifiers_:
        pipe = cc.estimator

        # Run every step except the final classifier
        Xt = X
        for _, step in pipe.steps[:-1]:
            Xt = step.transform(Xt)
        if not hasattr(Xt, "toarray"):      # keep sparse matrices as they are
            Xt = np.asarray(Xt)

        booster = pipe.steps[-1][1].get_booster()
        raw = booster.predict(xgb.DMatrix(Xt, feature_names=booster.feature_names))

        probs.append(cc.calibrators[0].predict(raw))
    return np.mean(probs, axis=0)


# The only columns that user will see and provide inputs.
class LoanApplication(BaseModel):  # Pydantic Model (Validation)
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int


@app.post('/predict')
def predict(data: LoanApplication):
    input_df = pd.DataFrame([data.dict()])

    probability = float(safe_predict_proba(ml_model['model'], input_df)[0])

    threshold = float(ml_model["threshold"])
    prediction = int(probability >= threshold)

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")