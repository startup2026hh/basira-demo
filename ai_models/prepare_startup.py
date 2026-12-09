"""
ai_models/prepare_startup.py

Converts the raw AGH start-up recordings (.dat files: time <TAB> current, decimal comma) into one
small file. Put the .dat files (p0_*.dat, p1_*.dat, p2_*.dat, pi_*.dat) in  data/raw/startup/  and run:
    python ai_models/prepare_startup.py
The constant 10 A padding after the start-up is removed. The supply voltage is read from the
file name (p1_120.dat = one broken bar, supplied at 120 V).
"""

import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from startup_model import clean_startup  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw", "startup")
OUT = os.path.join(ROOT, "data", "processed", "startup_replay.npz")


def load_dat(path):
    text = open(path, encoding="utf-8-sig").read().replace(",", ".")
    return np.array([float(line.split("\t")[1]) for line in text.strip().splitlines()])


def main():
    names, classes, volts, signals = [], [], [], []
    for path in sorted(glob.glob(os.path.join(RAW, "*.dat"))):
        name = os.path.basename(path)[:-4]
        cls, volt = name.split("_")
        signals.append(clean_startup(load_dat(path)).astype(np.float32))
        names.append(name)
        classes.append(cls)
        volts.append(int(volt))
    if not signals:
        raise SystemExit(f"No .dat file found in {RAW}")
    lengths = np.array([len(s) for s in signals])
    flat = np.concatenate(signals)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, names=np.array(names), classes=np.array(classes), volts=np.array(volts),
                        lengths=lengths, flat=flat)
    print("Saved", OUT, "-", len(names), "start-ups")


if __name__ == "__main__":
    main()
