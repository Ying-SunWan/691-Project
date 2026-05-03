import threading
import concurrent.futures
import sys
import time
import json
import os
import gc

from mcml.Layer import buildLayers
from mcml.Grid import Grid
from mcml.propagate import *
# from mcml.visualize import *

N_WORKERS = 20

if __name__ == "__main__":
    inputPath = "./oximetry/inputs/"
    outputPath = "./oximetry/outputs/"

    for root, dirs, files in os.walk(inputPath):
        for filename in files:

            # if filename.split('_')[0] == 'fingertip':
            #     continue

            # if filename in os.listdir("./oximetry/outputs/"):
            #     continue

            print(f'Now simulating: {filename}')
            layerParamsPath = f'{inputPath}{filename}'
            with open(layerParamsPath, 'r') as f:
                layerParams = json.load(f)
                
            # gridParamsPath = './oximetry/simulationParameters/wristSimulationParams.json'
            gridParamsPath = './oximetry/simulationParameters/simulationParams.json'
            with open(gridParamsPath, 'r') as f:
                gridParams = json.load(f)

            layers = buildLayers(layerParams)
            grid = Grid(**gridParams['grid'])

            n_photons = gridParams['num_photons']
            
            lock = threading.Lock()
            with concurrent.futures.ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
                with lock:
                    print(
                        f"Simulation started with {N_WORKERS} workers...",
                        flush=True,
                    )
                _start = time.perf_counter()
                outputs = propagatePacketParallel(n_photons, grid, layers, N_WORKERS, executor, lock)
                elapsed = time.perf_counter() - _start

                with lock:
                    print(
                        f"\rSimulation finished in {elapsed:.4g} sec."
                    )
                    sys.stdout.flush()

                    print(f"Writing outputs to {outputPath}{filename}...")
                    writeOut(outputs, f'{outputPath}{filename}')

            del outputs, grid, layers, layerParams, gridParams, lock
            gc.collect()

            # fig = visualize_A(grid, outputs.A_rz)
            # fig.show()
