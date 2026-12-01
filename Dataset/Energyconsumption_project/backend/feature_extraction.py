import numpy as np

def extract_features(speed, passengers):
    return [
        np.mean(speed),
        np.max(speed),
        np.var(speed),
        passengers
    ]
