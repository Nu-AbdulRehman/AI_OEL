# AI_OEL: CIFAR-10 Perceptron and MLP

Run locally:

```
pip install -r requirements-dev.txt
pytest -m "not slow"
python -m src.train          # trains and writes artifacts/best_model.pth
streamlit run app/streamlit_app.py
```

Deployed app: pending (Streamlit Community Cloud, main file `app/streamlit_app.py`).
