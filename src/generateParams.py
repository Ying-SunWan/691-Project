import json
import re
import numpy as np

def getMuaBaseline(wavelength):
    return 7.84 * 10**7 * wavelength**(-3.255)

def getMuaMelanin(wavelength):
    return 6.6 * 10**10 * wavelength**(-3.33)

def getMua(wavelength, concWater, concMelanin, concBlood, percArterial, percArterialSpO2, percVenousSpO2, muaBlood):
    concBaseline = 1 - concBlood - concWater - concMelanin
    muaBaseline = getMuaMelanin(wavelength)

    mua = concBaseline * muaBaseline + concWater * muaWater

    if concMelanin > 0:
        muaMelanin = getMuaMelanin(wavelength)
        mua += concMelanin * muaMelanin

    if concBlood > 0:
        muaHb = muaBlood[["lambda"==wavelength]]["Hb"]
        muaHbO2  = muaBlood[["lambda"==wavelength]]["Hb02"]

        muaArterial = percArterialSpO2 * muaHbO2 + (1 - percArterialSpO2) * muaHb
        muaVenous = percVenousSpO2 * muaHbO2 + (1 - percVenousSpO2) * muaHb

        concArterial = percArterial * concBlood
        concVenous = (1 - percArterial) * concBlood

        mua += concArterial * muaArterial
        mua += concVenous * muaVenous

    return mua

def getMus(wavelength, a, b, g, aPrime=None, concRayleigh=None, bMie=None):
    wavelengthNorm = wavelength / 500.0

    if aPrime and concRayleigh and bMie:
        rayleigh = concRayleigh * wavelengthNorm**(-4)
        mie = (1 - concRayleigh) * wavelengthNorm**(-bMie)
        reducedMus = aPrime * (rayleigh + mie)
    else:
        reducedMus = a * wavelengthNorm**(-b)

    mus = reducedMus / (1 - g)
    return mus

if __name__ == "__main__":
    tissuePropsPath = './inputs/tissueProperties.json'
    muaBloodPath = './inputs/muaBlood.txt'

    wavelengths = np.arange(410, 660, 50)
    wavelengths = np.append(wavelengths, 940)  # IR

    with open(tissuePropsPath, 'r') as f:
        tissueProps = json.load(f)
    concMelanin = [0.0255, 0.305]

    with open(muaBloodPath, 'r') as f:
        muaBlood = f.readlines()[1:]
    muaBlood = [re.split(r'\W+', line)[:3] for line in muaBlood]
    percArterialSpO2 = 0.97
    percVenousSpO2 = 0.87


    percArterial = 0.5 

    for wavelength in wavelengths:
        layers = []
        for layerId in tissueProps.keys():
            layerProps = tissueProps[layerId]

            concBlood = layerProps["concBlood"]
            concWater = layerProps["concWater"]

            n = layerProps["n"]
            g = layerProps["g"]

            mua = getMua(wavelength, concWater, concMelanin, concBlood, percArterial, percArterialSpO2, percVenousSpO2, muaBlood)
            mus = getMus(wavelength, a=68.7, b=1.0, g=0.9)
            layers.append({
                "wavelength": wavelength,
                "n": n,
                "mua": mua,
                "mus": mus,
                "g": g,
            })

        with open(f'./inputs/layerParams_{wavelength}.json', 'w') as file:
            json.dump(layers, file, indent=4)
