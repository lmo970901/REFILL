"""Latency file resolver: a re-measured <name>_g01.csv (GPU 0/1 alone, 2026-10-19)
supersedes <name>.csv; the original file is kept on disk."""
import os


def lat_path(f):
    g = f[:-4] + "_g01.csv"
    return g if os.path.exists(g) else f
