import threading
import concurrent.futures
import sys
import time

from src.Layer import Layer, buildLayers
from src.Grid import Grid
from src.propagate import *
from src.propagate import propagatePacketParallel
from src.visualize import *

if __name__ == "__main__":
    params = {
        "num_photons": 10000,

        "grid": {
            "Nr": 100,
            "Nz": 100,
            "Na": 100,
            "dr": 0.01,
            "dz": 0.01
        },

        "layers": [
            {
                "n":   1.0
            },
            {
                "n":   1.37,
                "mua": 0.1,
                "mus": 1,
                "g":   0.9,
                "d":   0.1
            },
            {
                "n":   1.37,
                "mua": 0.5,
                "mus": 1,
                "g":   0.9,
                "d":   0.1
            },
            {
                "n":   1.37,
                "mua": 1,
                "mus": 5,
                "g":   0.9,
                "d":   0.1
            },
            {
                "n":   1.0
            }
        ]
    }

    layers = buildLayers(params)
    grid = Grid(**params['grid'])

    n_photons = params['num_photons']
    n_workers = 10

    lock = threading.Lock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        with lock:
            print(
                f"Simulation started with {n_workers} workers...",
                flush=True,
            )
        _start = time.perf_counter()
        outputs = propagatePacketParallel(n_photons, grid, layers, n_workers, executor, lock)
        elapsed = time.perf_counter() - _start

        with lock:
            print(
                f"\rSimulation finished in {elapsed:.4g} sec."
            )
            sys.stdout.flush()

    fig = visualize_A(grid, outputs.A_rz)
    fig.show()