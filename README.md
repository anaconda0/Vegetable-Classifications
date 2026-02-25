# Vegetable Classifier (Streamlit)

A simple Streamlit app to run inference with a ResNet50-based vegetable classifier.

## Prerequisites
- Python 3.9+
- `tensorflow` (TF backend), `keras` (standalone Keras v3), `streamlit`

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Model Files
Place one of these next to `app.py`:
- `resnet50_inference.keras` (preferred)
- `vegetable_classifier_fixed.keras`
- `vegetable_classifier_sm/` (SavedModel directory)

The app auto-detects the first available file above. You can override the path from the sidebar.

## Run
```powershell
streamlit run app.py
```

## Notes
- The app uses standalone `keras.models.load_model(..., safe_mode=False)` to handle Keras v3 deserialization.
- Preprocessing matches training: resize to 224×224, convert to RGB, divide by 255.
- If the model fails to load, ensure it was saved with the same major Keras version used here (Keras 3) or try re-exporting as a clean inference model.
