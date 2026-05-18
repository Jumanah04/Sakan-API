import os, time, logging, threading, joblib, warnings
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
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
