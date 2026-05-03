import json
import re
import numpy as np

TISSUE_PROPS_PATH_NONIR = './oximetry/simulationParameters/tissuePropertiesNonIR.json'
TISSUE_PROPS_PATH_IR = './oximetry/simulationParameters/tissuePropertiesIR.json'
E_BLOOD_PATH = './oximetry/simulationParameters/eBlood.txt'
MUA_WATER_PATH = './oximetry/simulationParameters/muaWater.txt'

ARTERIAL_BLOOD_FRACTION = 0.5
PULSE_ARTERIAL_FRACTION = 0.1

def getMuaBaseline(wavelength, concBaseline):
    muaBaseline = 7.84E7 * wavelength**(-3.255)
    muaBaseline *= concBaseline
    return muaBaseline

def getMuaWater(wavelength, concWater):
    if wavelength != 940:
        with open(MUA_WATER_PATH, 'r') as f:
            muaWater = f.readlines()[1:]
        muaWater = {
            float(parts[0]): float(parts[1])
            for parts in (re.split('\t', line)[:2] for line in muaWater)
        }
        return muaWater[float(wavelength)] / 100 * concWater
    
    else:
        return 2.674 * concWater

def getMuaMelanin(wavelength, concMelanin):
    muaMelanin = 6.6E10 * wavelength**(-3.33)
    muaMelanin *= concMelanin
    return muaMelanin

def getMuaBlood(wavelength, concArterial, concVenous, percArterialSpO2, percVenousSpO2):
    with open(E_BLOOD_PATH, 'r') as f:
        muaBlood = f.readlines()[1:]

    muaBlood = {
        int(float(parts[0])): [float(parts[1]), float(parts[2])]
        for parts in (line.strip().split('\t')[:3] for line in muaBlood)
    }

    eHbO2 = muaBlood[wavelength][0]
    eHb = muaBlood[wavelength][1]

    muaHbO2 = 0.0054 * eHbO2
    muaHb = 0.0054 * eHb

    muaArterial = percArterialSpO2 * muaHbO2 + (1 - percArterialSpO2) * muaHb
    muaVenous = percVenousSpO2 * muaHbO2 + (1 - percVenousSpO2) * muaHb

    muaArterial *= concArterial
    muaVenous *= concVenous

    return muaArterial + muaVenous

def getMua(
    wavelength, 
    concWater, 
    concArterial, 
    concVenous, 
    percArterialSpO2=0.97, 
    percVenousSpO2=0.87, 
    concMelanin=0
):
    concBaseline = 1 - concArterial - concVenous - concWater - concMelanin
    if concBaseline < 0:
        raise ValueError("Invalid tissue composition: sum of concentrations exceeds 1.")
    mua = getMuaBaseline(wavelength, concBaseline)

    mua += getMuaWater(wavelength, concWater)

    if concMelanin > 0:
        mua += getMuaMelanin(wavelength, concMelanin)

    if concArterial + concVenous > 0:
        mua += getMuaBlood(wavelength, concArterial, concVenous, percArterialSpO2, percVenousSpO2)

    return mua

def getMusEqn1(wavelength, a, b, g):
    wavelengthNorm = wavelength / 500.0
    reducedMus = a * wavelengthNorm**(-b)

    mus = reducedMus / (1 - g)
    return reducedMus, mus

def getMusEqn2(wavelength, aPrime, concRayleigh, bMie, g):
    wavelengthNorm = wavelength / 500.0

    rayleigh = concRayleigh * wavelengthNorm**(-4)
    mie = (1 - concRayleigh) * wavelengthNorm**(-bMie)
    reducedMus = aPrime * (rayleigh + mie)

    mus = reducedMus / (1 - g)
    return reducedMus, mus

def getConcMelanin(layerId, cMelanin):
    if layerId.split('_')[0] == "epidermis":
        if layerId.split('_')[1] == "2":
            return cMelanin * 0.2
        else:
            return cMelanin
    else:
        return 0.0

if __name__ == "__main__":
    # model = 'wristModel'
    model = 'fingertipModel'

    modelPath = f'./oximetry/simulationParameters/{model}.json'
    with open(modelPath, 'r') as f:
        modelProps = json.load(f)

    with open(TISSUE_PROPS_PATH_NONIR, 'r') as f:
        tissueProps = json.load(f)

    wavelengths = np.arange(400, 700, 50)
    wavelengths = np.append(wavelengths, 940)

    percArterialSpO2 = range(70, 101, 5)

    for arterialSpO2Percent in percArterialSpO2:
        arterialSpO2 = arterialSpO2Percent / 100
        for wavelength in wavelengths:
            for stage in ['systole', 'diastole']:
                for cMelanin in [0.0255, 0.305]:
                    layers = [{"n": 1.0}]
                    for layerId in modelProps:
                        layer = tissueProps[layerId.split('_')[0]]
                        concBlood = layer["concBlood"]
                        concWater = layer["concWater"]
                        concArterial = 0.75 * concBlood if stage == 'systole' else 0.5 * concBlood 
                        concVenous = 0.5 * concBlood

                        mua = getMua(
                            wavelength = wavelength, 
                            concWater = concWater,
                            concArterial = concArterial, 
                            concVenous = concVenous,  
                            percArterialSpO2=arterialSpO2, 
                            percVenousSpO2=arterialSpO2 * 0.8, 
                            concMelanin = getConcMelanin(layerId, cMelanin),
                        )

                        reducedMus, mus = getMusEqn2(
                            wavelength = wavelength, 
                            aPrime = layer["aPrime"], 
                            concRayleigh = layer["fracRayleigh"], 
                            bMie = layer["bMie"], 
                            g = layer["g"],
                        )
                        
                        layers.append({
                            "n": layer["n"],
                            "mua": mua,
                            "mus": mus,
                            "g": layer["g"],
                            "d": modelProps[layerId]['d'] / 10,
                        })

                    layers.append({"n": 1.0})

                    with open(f'./oximetry/inputs/{model.split("M")[0]}_lambda{wavelength}_melanin{cMelanin}_oxygenation{arterialSpO2Percent}_{stage}.json', 'w') as file:
                        json.dump(layers, file, indent=4)
