import numpy as np
import json
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

MUT_BLOOD_PATH = './oximetry/simulationParameters/eBlood.txt'

def loadParams(model, melanin, arterialSpO2, wavelength, root='./oximetry/outputs/'):
    diastolePath = f'{root}{model}_lambda{wavelength}_melanin{melanin}_oxygenation{arterialSpO2}_diastole.json'
    with open(diastolePath, 'r') as f:
        diastole = json.load(f)
    systolePath = f'{root}{model}_lambda{wavelength}_melanin{melanin}_oxygenation{arterialSpO2}_systole.json'
    with open(systolePath, 'r') as f:
        systole = json.load(f)
    return diastole, systole

def getMutOx(wavelength):
    with open(MUT_BLOOD_PATH, 'r') as f:
        mutBlood = f.readlines()[1:]
    mutBlood = {
        int(float(parts[0])): [float(parts[1]), float(parts[2])]
        for parts in (line.strip().split('\t')[:3] for line in mutBlood)
    }
    mutHb = mutBlood[wavelength][0]
    mutHbO2  = mutBlood[wavelength][1]
    
    return np.array([mutHbO2, mutHb])

def calcOD(mcmlOut):
    T = float(np.sum(mcmlOut))
    return -np.log10(T)

def calcSpO2(diastole1, systole1, diastole2, systole2, E1, E2):
    deltaOD1 = calcOD(systole1) - calcOD(diastole1)
    deltaOD2 = calcOD(systole2) - calcOD(diastole2)
    deltaOD = np.array([deltaOD1, deltaOD2])

    E = np.vstack([E1, E2])

    C, _, _, _ = np.linalg.lstsq(E, deltaOD, rcond=None)

    Cox, Cdox = C

    SpO2 = Cox / (Cox + Cdox) * 100
    return SpO2


def calcR(diastole1, systole1, diastole2, systole2):
    AC1 = np.abs(systole1 - diastole1)
    DC1 = diastole1

    AC2 = np.abs(systole2 - diastole2)
    DC2 = diastole2
    
    R1 = (AC1 / DC1)
    R2 = (AC2 / DC2)

    return  R1, R2, R1 / R2

if __name__ == "__main__":
    irWavelength = 940
    # sampleWavelengths = np.arange(410, 710, 50)
    sampleWavelengths = np.arange(400, 700, 50)

    df = pd.DataFrame({
        "Wavelength": [],
        "Oxygenation %": [], 
        "Melanin %":[], 
        "sample R":[],
        "ir R":[],
        "R":[],
        "OD method SpO2": [],
    })

    E2 = getMutOx(irWavelength)
    
    for arterialSpO2 in [90]: #range(70, 101, 5):
        for sampleWavelength in sampleWavelengths:
            for melanin in [0.0255, 0.305]:
                irDiastole, irSystole = loadParams("fingertip", melanin, arterialSpO2, irWavelength, root='./oximetry/outputs/')
                sampleDiastole, sampleSystole = loadParams("fingertip", melanin, arterialSpO2, sampleWavelength, root='./oximetry/outputs/')

                sampleR, irR, R = calcR(sampleDiastole['Rd'], sampleSystole['Rd'], irDiastole['Rd'], irSystole['Rd'])

                E1 = getMutOx(sampleWavelength)

                df.loc[len(df)] = [
                    sampleWavelength,
                    arterialSpO2,
                    melanin * 100,
                    sampleR,
                    irR, 
                    R,
                    calcSpO2(sampleDiastole['Rd'], sampleSystole['Rd'], irDiastole['Rd'], irSystole['Rd'], E1, E2)
                ]

    fig = px.line(
        df,
        x="Wavelength",
        y="R",
        color="Melanin %",
        template="plotly_white",
    )
    fig.update_layout(
        width=700,
        height=500
    )
    fig.show()