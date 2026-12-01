def fleet_cost(energy_per_bus, number_of_buses, tariff):

    # -------- Total Fleet Energy --------
    total_energy = energy_per_bus * number_of_buses

    # -------- Operational Cost --------
    total_cost = total_energy * tariff

    # -------- CO2 Savings Estimate --------
    # Approx EV grid emission factor
    co2_saved = total_energy * 0.82   # kg CO2 saved

    # -------- Monthly Fleet Estimation --------
    monthly_energy = total_energy * 30
    monthly_cost = total_cost * 30
    monthly_co2_saved = co2_saved * 30

    return total_energy, total_cost, co2_saved, monthly_energy, monthly_cost, monthly_co2_saved