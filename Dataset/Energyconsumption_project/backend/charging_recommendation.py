def charging_recommendation(soc, energy):

    if soc < 30 or energy > soc * 3:
        return "Charge immediately"

    elif soc < 50:
        return "Charging recommended soon"

    else:
        return "Charging can be delayed"