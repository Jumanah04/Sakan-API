import os, time, logging, joblib, warnings
import numpy as np
import gdown
from flask import Flask, request, jsonify
import firebase_admin
from firebase_admin import credentials, firestore
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
log = logging.getLogger('sakan')

KEY_FILE_ID    = '1x1sdJjFpfVR0pJU3SUnoLBytQ5e1VZki'
DATASET_FLD_ID = '1d_HH03wEhLwwqX2SZwAkHsEFp8avnmgb'
KEY_PATH       = 'serviceAccountKey.json'
MODEL_DIR      = 'Model'
CACHE_TTL      = 10

if not os.path.exists(KEY_PATH):
    gdown.download(id=KEY_FILE_ID, output=KEY_PATH, quiet=True)
if not os.path.exists(MODEL_DIR):
    gdown.download_folder(id=DATASET_FLD_ID, output='.', quiet=True, use_cookies=False)

config     = joblib.load(f'{MODEL_DIR}/config.pkl')
ohe        = joblib.load(f'{MODEL_DIR}/ohe.pkl')
scaler_num = joblib.load(f'{MODEL_DIR}/scaler_num.pkl')
WEIGHTS     = config['WEIGHTS']
ALL_COLS    = config['ALL_COLS']
BUDGET_NORM = config['BUDGET_NORM']

if not firebase_admin._apps:
    firebase_admin.initialize_app(credentials.Certificate(KEY_PATH))
db = firestore.client()

app = Flask(__name__)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200

@app.route('/recommend', methods=['POST'])
def recommend():
    body    = request.get_json(silent=True) or {}
    user_id = str(body.get('user_id', '')).strip()
    if not user_id:
        return jsonify({'error': 'user_id is required'}), 400
    return jsonify({'user_id': user_id, 'recommendations': []}), 200

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
