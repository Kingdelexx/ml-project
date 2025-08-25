import json
from pathlib import Path
import joblib
import pandas as pd
from django.http import JsonResponse, HttpResponseBadRequest
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

ARTIFACT_MODEL = Path('artifacts/student_success_pipeline.joblib')
ARTIFACT_SCHEMA = Path('artifacts/schema.json')

_model = None
_schema = None

def load_artifacts():
    global _model, _schema
    if _model is None:
        if not ARTIFACT_MODEL.exists():
            raise RuntimeError('Model artifact not found. Run train.py first.')
        _model = joblib.load(ARTIFACT_MODEL)
    if _schema is None:
        if not ARTIFACT_SCHEMA.exists():
            raise RuntimeError('Schema file not found. Run train.py first.')
        import json
        _schema = json.loads(ARTIFACT_SCHEMA.read_text(encoding='utf-8'))
    return _model, _schema

def predict_page(request):
    _, schema = load_artifacts()
    return render(request, 'predictor/predict.html', {'schema': schema})

@csrf_exempt  # For simplicity; in production use CSRF token
def api_predict(request):
    if request.method != 'POST':
        return HttpResponseBadRequest('POST only')
    try:
        if request.headers.get('Content-Type','').startswith('application/json'):
            payload = json.loads(request.body.decode('utf-8'))
        else:
            payload = request.POST.dict()
    except Exception:
        return HttpResponseBadRequest('Invalid JSON or form data')

    model, schema = load_artifacts()
    features = schema['features_all']
    # Coerce
    row = {}
    try:
        for f in features:
            v = payload.get(f, None)
            if f in schema['numeric']:
                row[f] = None if v in [None, '', 'null'] else float(v)
            else:
                row[f] = None if v in [None, ''] else str(v)
    except Exception as e:
        return HttpResponseBadRequest(f'Invalid input: {e}')

    X = pd.DataFrame([row], columns=features)
    pred = model.predict(X)[0]
    return JsonResponse({'prediction_scaled': float(pred)})
