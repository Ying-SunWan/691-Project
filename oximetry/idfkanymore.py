import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

MUT_BLOOD_PATH = './oximetry/simulationParameters/eBlood.txt'
LENGTHS = (np.arange(98, dtype=np.float64) + 0.5) * 0.001

def loadParams(model, melanin, arterialSpO2, wavelength, root='./oximetry/outputs/'):
    diastolePath = f'{root}{model}_lambda{wavelength}_melanin{melanin}_oxygenation{arterialSpO2}_diastole.json'
    with open(diastolePath, 'r') as f:
        diastole = json.load(f)
    systolePath = f'{root}{model}_lambda{wavelength}_melanin{melanin}_oxygenation{arterialSpO2}_systole.json'
    with open(systolePath, 'r') as f:
        systole = json.load(f)
    return diastole, systole

def calcScaledMueffLayer(mcmlIn):
    mueff = [1 / (param["mua"] + param["mus"] * (1 - param["g"])) for param in mcmlIn[1:-1]]

    thicknesses = [bar["d"] for bar in mcmlIn if bar["n"]!=1]
    pathlength = [thicknesses[0]]
    for i in range(1, len(thicknesses)):
        pathlength.append(pathlength[i-1] + thicknesses[i])

    return np.array(mueff) / np.array(pathlength)

def calcTheoreticalAbsorption(mcmlIn):
    absorption = []

    layer_starts = np.cumsum([0] + [bar['d'] for bar in mcmlIn[1:-1]])
    layer_index = 1
    I_in = 1.0

    for depth in LENGTHS:

        # Move to correct layer
        while layer_index < len(layer_starts)-1 and depth > layer_starts[layer_index]:
            # update intensity entering next layer
            prev = mcmlIn[layer_index]
            mua = prev["mua"]
            musp = prev["mus"] * (1 - prev["g"])
            mueff_prev = np.sqrt(3 * mua * (mua + musp))

            thickness = prev["d"]
            I_in *= np.exp(-mueff_prev * thickness)

            layer_index += 1

        layer = mcmlIn[layer_index]

        if layer["n"] == 1:
            absorption.append(0)
            continue

        mua = layer["mua"]
        musp = layer["mus"] * (1 - layer["g"])
        mueff = np.sqrt(3 * mua * (mua + musp))

        z_local = depth - layer_starts[layer_index-1]

        A = I_in * np.exp(-mueff * z_local)

        # convert intensity → absorption density
        A *= mua

        absorption.append(A)

    return np.array(absorption)
    

if __name__ == "__main__":
    irWavelength = 940
    sampleWavelengths = np.array([660])

    scale = []

    for arterialSpO2 in range(70, 101, 5):
        for sampleWavelength in sampleWavelengths:
            for melanin in [0.155]:
                diastoleIn, systoleIn = loadParams("fingertip", melanin, arterialSpO2, sampleWavelength, root='./oximetry/inputs/')
                sampleDiastoleOut, sampleSystoleOut = loadParams("fingertip", melanin, arterialSpO2, sampleWavelength, root='./oximetry/outputs/')
                irDiastoleOut, irSystoleOut = loadParams("fingertip", melanin, arterialSpO2, irWavelength, root='./oximetry/outputs/')

                aDiastole = [bar for bar in sampleDiastoleOut['A_z']]
                aTheoryDiastole = calcTheoreticalAbsorption(diastoleIn)

                aSystole = [bar for bar in sampleDiastoleOut['A_z']]
                aTheorySystole = calcTheoreticalAbsorption(systoleIn)

                bestI = 0.1
                residual = np.mean((bestI * aTheoryDiastole - aDiastole)**2)
                for i in np.arange(0.1, 10, 0.1):
                    candidateResidual = np.mean((i * aTheoryDiastole - aDiastole)**2)
                    if candidateResidual < residual:
                        bestI = i
                        residual = candidateResidual

                scale.append(bestI)

    fig = go.Figure()
    fig.add_traces([
        go.Scatter(
            x = LENGTHS,
            y = bestI * aTheoryDiastole,
            name = f"Theoretical Diastole * {bestI}"
        ),
        go.Scatter(
            x = LENGTHS,
            y = aDiastole,
            name = "MCML Diastole"
        ),

        # go.Scatter(
        #     x = LENGTHS,
        #     y = bestI * aTheorySystole,
        #     name = f"Theoretical Systole * {bestI}"
        # ),
        # go.Scatter(
        #     x = LENGTHS,
        #     y = aSystole,
        #     name = "MCML Systole"
        # )
    ]) 
    fig.update_layout(
        width=700,
        height=500
    )

    fig.show()
