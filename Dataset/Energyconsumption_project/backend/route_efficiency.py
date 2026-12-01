def route_efficiency(distance, energy):

    # Avoid division by zero
    if energy <= 0:
        return 0, "Efficiency cannot be calculated (energy ≤ 0)"

    # Efficiency calculation
    efficiency = energy / distance

    # Explanation for UI
    explanation = "Higher value means more efficient route."

    return efficiency, explanation