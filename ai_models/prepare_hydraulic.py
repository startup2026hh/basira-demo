"""
ai_models/prepare_hydraulic.py

Machine 3 uses REAL data: the UCI "Condition monitoring of hydraulic systems" test rig
(ZeMA, Saarbruecken). This script converts the raw text files into one small file with one
value per second:

  temperature 1..4 (TS1-TS4, degC, 1 Hz), motor power (EPS1, 100 Hz -> mean per second, W),
  vibration (VS1, mm/s, 1 Hz) and the labels of each 60-second cycle (profile.txt).

Put the unzipped dataset in  data/raw/hydraulic/  (TS1.txt ... profile.txt) and run:
    python ai_models/prepare_hydraulic.py
"""

import argparse
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_RAW = os.path.join(ROOT, "data", "raw", "hydraulic")
OUT = os.path.join(ROOT, "data", "processed", "hydraulic_replay.npz")


def prepare(raw_dir=DEFAULT_RAW, out_path=OUT):
    ts = np.stack([np.loadtxt(os.path.join(raw_dir, f"TS{i}.txt")) for i in range(1, 5)], axis=2)
    vib = np.loadtxt(os.path.join(raw_dir, "VS1.txt"))
    eps = np.loadtxt(os.path.join(raw_dir, "EPS1.txt"))
    power = eps.reshape(len(eps), 60, 100).mean(axis=2)
    labels = np.loadtxt(os.path.join(raw_dir, "profile.txt")).astype(int)
    assert ts.shape == (2205, 60, 4) and vib.shape == (2205, 60) and power.shape == (2205, 60)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, temps=ts.astype(np.float32), power=power.astype(np.float32),
                        vib=vib.astype(np.float32), labels=labels)
    print("Saved", out_path, "-", ts.shape[0], "cycles of", ts.shape[1], "seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=DEFAULT_RAW)
    prepare(p.parse_args().raw)
