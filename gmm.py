pip install pandas numpy scikit-learn matplotlib

import pandas as pd

data = pd.read_csv("/Users/amritajain/Downloads/fr1_42_clean.csv")

def get_pooled_data(data, bin_id):
    pooled = data[data["BIN_INDEX"] == bin_id][["AVERAGE_GAZE_X_BIN", "AVERAGE_GAZE_Y_BIN"]].dropna()
    return pooled.values  # numpy array for sklearn

import numpy as np
from sklearn.mixture import GaussianMixture

def fit_gmm_bic(X, max_k=10):
    best_gmm = None
    best_bic = np.inf
    
    for k in range(1, max_k + 1):
        gmm = GaussianMixture(n_components=k, covariance_type='full', random_state=42)
        gmm.fit(X)
        
        bic = gmm.bic(X)
        
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm
    
    return best_gmm, best_bic

results = {}

for b in sorted(data["BIN_INDEX"].unique()):
    X = get_pooled_data(data, b)
    
    gmm, bic = fit_gmm_bic(X)
    
    results[b] = {
        "model": gmm,
        "bic": bic,
        "n_clusters": gmm.n_components
    }
    
    print(f"Bin {b}: K = {gmm.n_components}, BIC = {bic}")