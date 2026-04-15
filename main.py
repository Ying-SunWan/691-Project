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
    layers = [
        Layer(1, 0, 0, 0, 0),
        Layer(1.37, 1, 10, 0.9, 0.1),
        Layer(1.37, 1, 10, 0.0, 0.1),
        Layer(1.37, 2, 10, 0.7, 0.2),
        Layer(1, 0, 0, 0, 0),
    ]
    layers = {
        "num_photons": 100000,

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
                "mua": 1,
                "mus": 1,
                "g":   0.9,
                "d":   0.1
            },
            {
                "n":   1.37,
                "mua": 5,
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
    layers = buildLayers(layers)

    grid = Grid(50, 50, 50, 0.001, 0.001)

    n_photons = 1000000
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

    fig = visualize_A(grid, outputs.Rd_ra)
    fig.show()