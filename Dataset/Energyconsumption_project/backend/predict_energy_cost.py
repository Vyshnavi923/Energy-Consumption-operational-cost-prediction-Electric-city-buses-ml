def predict_energy_cost(model, input_features):

    energy = model.predict([input_features])[0]

    # prevent negative/zero collapse
    if energy <= 0:
        energy = 50  # fallback realistic value

    tariff = 8

    cost = energy * tariff

    return energy, cost