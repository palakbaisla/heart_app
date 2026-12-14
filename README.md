# Heart Disease Prediction App

A Streamlit machine-learning demo that compares Logistic Regression and Decision Tree classifiers on a small set of health measurements. Choose a model, enter the values in the form, and view its predicted class.

**Live app:** [Open the Heart Disease Prediction App](https://palakbaisla-heart-app-app-p7xwwm.streamlit.app/)

![Heart disease prediction workflow](docs/overview.svg)

> **Not medical advice:** This project is for educational demonstration only. Its output is not a diagnosis or substitute for advice from a qualified healthcare professional.

## Inputs and output

The app accepts age, sex, chest-pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, ST depression (`Oldpeak`), and ST slope. Categorical values are converted to numeric codes before prediction.

The selected classifier returns one of two classes. The interface describes the result as “likely” or “unlikely”; it does not display a calibrated probability or explain a clinical decision.

## Run locally

Requires Python 3. Install dependencies and launch the app:

```bash
git clone https://github.com/palakbaisla/heart_app.git
cd heart_app
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). The app reads `heart.csv`, `log_model.pkl`, and `tree_model.pkl` from the repository root.

## Models and data

The repository includes pre-trained Logistic Regression and Decision Tree model files. The app lets you select either model and optionally calculate accuracy on a train/test split from `heart.csv`. The training helper `train_and_save_models()` in `app.py` can regenerate the model files; it is not called automatically when the app starts.

The dataset includes the feature columns listed above and a `HeartDisease` target. Review the dataset and model limitations before interpreting any output; the demo does not establish that its predictions generalize to other populations or clinical settings.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit form, model selection, prediction, and optional accuracy display |
| `heart.csv` | Tabular data used by the training and accuracy workflow |
| `log_model.pkl` | Saved Logistic Regression model |
| `tree_model.pkl` | Saved Decision Tree model |
| `requirements.txt` | Python dependencies |
| `docs/overview.svg` | README prediction-flow illustration |
