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

NATIONALITY_MAP = {
    'السعودية': 'سعودي', 'السعودية ': 'سعودي',
    'مصر': 'مصري', 'مصري': 'مصري',
    'اليمن': 'يمني', 'يمني': 'يمني',
    'سوريا': 'سوري', 'سوري': 'سوري',
    'الأردن': 'أردني', 'أردني': 'أردني',
    'باكستان': 'باكستاني', 'باكستاني': 'باكستاني',
    'الهند': 'هندي', 'هندي': 'هندي',
    'الفلبين': 'فلبيني', 'فلبيني': 'فلبيني',
    'السودان': 'سوداني', 'سوداني': 'سوداني',
}

def _map_nationality(v):
    return NATIONALITY_MAP.get((v or '').strip(), 'سعودي')

def _map_age_range(v):
    try:
        age = int(str(v).replace(' ', '').split('-')[0])
        if   age <= 22: return '18-22'
        elif age <= 27: return '23-27'
        elif age <= 32: return '28-32'
        elif age <= 40: return '33-40'
        else:           return '41+'
    except Exception:
        return '23-27'

def _map_smoking(v):
    if isinstance(v, bool): return 'يدخن' if v else 'لا يدخن'
    return 'يدخن' if str(v).lower() in ('true', '1') else 'لا يدخن'

def _map_pets(v):
    if isinstance(v, bool):
        return 'لا يمانع الحيوانات الأليفة' if v else 'يفضل بدون حيوانات'
    return 'لا يمانع الحيوانات الأليفة' if str(v).lower() in ('true', '1') else 'يفضل بدون حيوانات'

def _encode(pref: dict) -> np.ndarray:
    row_cat = [
        _map_nationality(pref.get('nationality', '')),
        _map_age_range(pref.get('ageRange', '23-27')),
        pref.get('sleepTime', 'متوسط (10م - 12م)'),
        pref.get('cleanlinessLevel', 'نظيف بشكل معقول'),
        _map_smoking(pref.get('smoking', False)),
        _map_pets(pref.get('pet', False)),
    ]
    X_cat = ohe.transform([row_cat])
    X_num = scaler_num.transform([[float(pref.get('budget', 0)) / BUDGET_NORM]])
    return (np.hstack([X_cat, X_num]) * WEIGHTS).astype(float)

_cache = {'data': None, 'ts': 0}

def _fetch() -> dict:
    global _cache
    if _cache['data'] and (time.time() - _cache['ts']) < CACHE_TTL:
        return _cache['data']
    users = {d.id: d.to_dict() for d in db.collection('User').stream()
             if d.to_dict().get('status', False)}
    prefs = {d.id: d.to_dict() for d in db.collection('Roommate Preferences').stream()}
    uid_pref = {}
    for pref in prefs.values():
        uid = pref.get('userId', '')
        if uid:
            uid_pref[uid] = pref
    ids, vecs = [], []
    for uid, pref in uid_pref.items():
        if uid not in users: continue
        if not pref.get('gender', ''): continue
        ids.append(uid)
        vecs.append(_encode(pref))
    _cache = {'data': {'users': users, 'prefs': prefs, 'uid_pref': uid_pref,
              'ids': ids, 'X': np.vstack(vecs) if vecs else np.empty((0, len(ALL_COLS)))},
              'ts': time.time()}
    return _cache['data']

def _recommend(user_id: str, top_k: int) -> list:
    d = _fetch()
    ids, X, users, uid_pref = d['ids'], d['X'], d['users'], d['uid_pref']
    if user_id not in ids:
        raise ValueError(f'User {user_id} not found or inactive.')
    u_pref = uid_pref[user_id]
    u_gender = u_pref.get('gender', '')
    u_smoke = _map_smoking(u_pref.get('smoking', False))
    eligible_ids, eligible_vecs = [], []
    for i, uid in enumerate(ids):
        if uid == user_id: continue
        p = uid_pref.get(uid, {})
        if p.get('gender', '') != u_gender: continue
        if _map_smoking(p.get('smoking', False)) != u_smoke: continue
        eligible_ids.append(uid)
        eligible_vecs.append(X[i])
    if not eligible_ids:
        return []
    eligible_X = np.vstack(eligible_vecs)
    q_vec = X[ids.index(user_id)].reshape(1, -1)
    k = min(top_k, len(eligible_ids))
    knn = NearestNeighbors(n_neighbors=k, metric='cosine', algorithm='brute', n_jobs=-1)
    knn.fit(eligible_X)
    dists, idxs = knn.kneighbors(q_vec)
    results = []
    for nb_pos, dist in zip(idxs[0], dists[0]):
        nb_id = eligible_ids[nb_pos]
        u = users.get(nb_id, {})
        p = uid_pref.get(nb_id, {})
        results.append({
            'user_id': nb_id,
            'first_name': u.get('firstName', ''),
            'last_name': u.get('lastName', ''),
            'image': u.get('image', ''),
            'bio': u.get('bio', ''),
            'lifeStyle': u.get('lifeStyle', ''),
            'phone': u.get('phone', ''),
            'profession': p.get('profession', u.get('profession', '')),
            'gender': p.get('gender', ''),
            'nationality': _map_nationality(p.get('nationality', '')),
            'age_range': _map_age_range(p.get('ageRange', '')),
            'budget': p.get('budget', 0),
            'smoking': _map_smoking(p.get('smoking', False)),
            'pets': _map_pets(p.get('pet', False)),
            'sleepTime': p.get('sleepTime', ''),
            'cleanlinessLevel': p.get('cleanlinessLevel', ''),
            'compatibility_%': round((1 - float(dist)) * 100, 2),
        })
    return results

app = Flask(__name__)

@app.route('/recommend', methods=['POST'])
def recommend():
    body = request.get_json(silent=True) or {}
    user_id = str(body.get('user_id', '')).strip()
    if not user_id:
        return jsonify({'error': 'user_id is required'}), 400
    try:
        results = _recommend(user_id, top_k=5)
    except ValueError as e:
        return jsonify({'error': str(e)}), 404
    except Exception:
        log.exception('Recommendation error')
        return jsonify({'error': 'internal server error'}), 500
    return jsonify({'user_id': user_id, 'count': len(results), 'recommendations': results}), 200

@app.route('/health', methods=['GET'])
def health():
    d = _fetch()
    return jsonify({'status': 'ok', 'users_loaded': len(d['ids'])}), 200

@app.route('/sync', methods=['POST'])
def sync():
    _cache['ts'] = 0
    return jsonify({'status': 'cache invalidated'}), 200

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
