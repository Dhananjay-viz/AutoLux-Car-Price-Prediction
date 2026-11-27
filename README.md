# Car Price Prediction System

Streamlit web application using a Random Forest regression pipeline.

## Setup (Windows)

1. Put `car_price_practice_dataset.csv` in this folder. It must contain a target column named `Price_Lakh`.
2. Open this folder in VS Code and Terminal.
3. Create/activate virtual environment:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

4. Install packages:

```powershell
pip install -r requirements.txt
```

5. Train and save model:

```powershell
python train_model.py
```

6. Launch app:

```powershell
python -m streamlit run app.py
```

## Pages
Home, Dashboard, Predict Price, Prediction History, Dataset, About.

## Notes
- Prediction history is session-only and is cleared when the Streamlit session resets.
- This is an educational estimate, not a valuation guarantee.
