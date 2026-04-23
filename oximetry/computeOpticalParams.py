import json
import re
import numpy as np

TISSUE_PROPS_PATH_NONIR = './simulationParameters/tissuePropertiesNonIR.json'
TISSUE_PROPS_PATH_IR = './simulationParameters/tissuePropertiesIR.json'
MUA_BLOOD_PATH = './simulationParameters/muaBlood.txt'
MUA_WATER_PATH = './simulationParameters/muaWater.txt'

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
        return 0.2674 * concWater

def getMuaMelanin(wavelength, concMelanin):
    muaMelanin = 6.6E10 * wavelength**(-3.33)
    muaMelanin *= concMelanin
    return muaMelanin

def getMuaBlood(wavelength, concBlood, percArterial, percArterialSpO2, percVenousSpO2, x=150):
    with open(MUA_BLOOD_PATH, 'r') as f:
        muaBlood = f.readlines()[1:]

    muaBlood = {
        int(float(parts[0])): [float(parts[1]), float(parts[2])]
        for parts in (line.strip().split('\t')[:3] for line in muaBlood)
    }

    mutHb = muaBlood[wavelength][0]
    mutHbO2  = muaBlood[wavelength][1]

    muaHb = 2.303 * mutHb * x / 64500
    muaHbO2 = 2.303 * mutHbO2 * x / 64500

    muaArterial = percArterialSpO2 * muaHbO2 + (1 - percArterialSpO2) * muaHb
    muaVenous = percVenousSpO2 * muaHbO2 + (1 - percVenousSpO2) * muaHb

    concArterial = percArterial * concBlood
    concVenous = (1 - percArterial) * concBlood

    muaArterial *= concArterial
    muaVenous *= concVenous

    return muaArterial + muaVenous

def getMua(
    wavelength, 
    concWater, 
    concBlood, 
    percArterial, 
    percArterialSpO2=0.97, 
    percVenousSpO2=0.87, 
    concMelanin=0
):
    concBaseline = 1 - concBlood - concWater - concMelanin
    if concBaseline < 0:
        raise ValueError("Invalid tissue composition: sum of concentrations exceeds 1.")
    mua = getMuaBaseline(wavelength, concBaseline)

    mua += getMuaWater(wavelength, concWater)

    if concMelanin > 0:
        mua += getMuaMelanin(wavelength, concMelanin)

    if concBlood > 0:
        mua += getMuaBlood(wavelength, concBlood, percArterial, percArterialSpO2, percVenousSpO2)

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
    modelPath = './simulationParameters/fingertipModel.json'
    with open(modelPath, 'r') as f:
        modelProps = json.load(f)

    with open(TISSUE_PROPS_PATH_NONIR, 'r') as f:
        tissueProps = json.load(f)

    wavelengths = np.arange(410, 710, 50)

    percArterialSpO2 = 0.97
    percVenousSpO2 = 0.87

    for wavelength in wavelengths:
        for percArterial in [0.5, 0.66]:  # systole vs diastole
            for cMelanin in [0.0255, 0.155, 0.305]:
                layers = [{"n": 1.0}]
                for layerId in modelProps:
                    layer = tissueProps[layerId.split('_')[0]]

                    mua = getMua(
                        wavelength = wavelength, 
                        concWater = layer["concWater"], 
                        concBlood = layer["concBlood"], 
                        percArterial = percArterial, 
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
                        "mua": mua / 10,
                        "mus": reducedMus / 10,
                        # "reducedMus": reducedMus,
                        "g": layer["g"],
                        "d": modelProps[layerId]['d'],
                    })

                layers.append({"n": 1.0})

                stage = "systole" if percArterial==0.66 else "diastole"
                with open(f'./tissueModels/fingerpad_lambda{wavelength}_melanin{cMelanin}_{stage}.json', 'w') as file:
                    json.dump(layers, file, indent=4)

    # IR
    with open(TISSUE_PROPS_PATH_IR, 'r') as f:
        tissueProps = json.load(f)

    wavelength = 940
    for percArterial in [0.5, 0.66]:  # systole vs diastole
        for cMelanin in [0.0255, 0.155, 0.305]:
            layers = [{"n": 1.0}]
            for layerId in modelProps:
                layer = tissueProps[layerId.split('_')[0]]

                if "mua" in layer.keys():
                    mua = layer["mua"]
                else:
                    mua = getMua(
                        wavelength = wavelength, 
                        concWater = layer["concWater"], 
                        concBlood = layer["concBlood"], 
                        percArterial = percArterial, 
                        concMelanin = getConcMelanin(layerId, cMelanin),
                    )

                mus = layer["mus"]
                reducedMus = mus * (1 - layer["g"])

                layers.append({
                    "n": layer["n"],
                    "mua": mua,
                    "mus": mus,
                    "g": layer["g"],
                    "d": modelProps[layerId]['d'],
                })

            layers.append({"n": 1.0})

            stage = "systole" if percArterial==0.66 else "diastole"
            with open(f'./tissueModels/fingerpad_lambda{wavelength}_melanin{cMelanin}_{stage}.json', 'w') as file:
                json.dump(layers, file, indent=4)
