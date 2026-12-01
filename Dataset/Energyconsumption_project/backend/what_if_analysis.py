import numpy as np

def what_if(model, speed, soc, ac_power, acceleration, stop_count, passengers):

    # Create feature vector (same order as training)
    features = [
        speed,
        soc,
        ac_power,
        acceleration,
        stop_count,
        passengers
    ]

    # Convert to numpy array
    features = np.array(features).reshape(1, -1)

    # Predict energy consumption
    prediction = model.predict(features)[0]

    return prediction