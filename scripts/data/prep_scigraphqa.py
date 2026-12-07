#!/usr/bin/env python3
"""
SciGraphQA 3K test (alexshengzhili/SciCapQA-test-with-deplot) -> multi-turn
dialogue parquet for dialog_eval.py (real_dialogue_plan.md 1).

Graphs with at least 3 question-answer pairs, shuffled with a fixed seed;
the first 50 are the selection split, the next 200 the evaluation split.
Images live only inside the 18 GB img.zip of the training repo: the zip's
central directory is read with HTTP range requests and only the chosen
files are fetched.

Output (one row per turn, in dialogue order):
    scigraph_sel.parquet / scigraph_eval.parquet
    docId, turn, question, answers [gold answer], image {bytes, path}, caption

    python -I prep_scigraphqa.py      # needs rawdata/scigraphqa/test.parquet
"""
import io
import os
import random
import urllib.request
import zipfile

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "rawdata", "scigraphqa")
ZIP_URL = "https://huggingface.co/datasets/alexshengzhili/SciGraphQA-295K-train/resolve/main/img.zip"
N_SEL, N_EVAL, MIN_Q, SEED = 50, 200, 3, 0


class HttpRange(io.RawIOBase):
    """read-only seekable file over HTTP range requests (block cache)"""
    BLOCK = 1 << 20

    def __init__(self, url):
        self.url, self.pos, self.cache = url, 0, {}
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
            self.url = r.geturl()                    # follow the redirect once

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            lo, hi = i * self.BLOCK, min(self.size, (i + 1) * self.BLOCK) - 1
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        self.cache[i] = r.read()
                    break
                except Exception:
                    if attempt == 4:
                        raise
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        out, p = bytearray(), self.pos
        while len(out) < n:
            blk = self._block(p // self.BLOCK)
            s = p % self.BLOCK
            take = blk[s:s + n - len(out)]
            out += take
            p += len(take)
        b[:n] = out
        self.pos += n
        return n


def main():
    t = pd.read_parquet(os.path.join(RAW, "test.parquet"))
    t = t[t.q_a_pairs.map(len) >= MIN_Q].reset_index(drop=True)
    idx = list(range(len(t)))
    random.Random(SEED).shuffle(idx)
    pick = {"sel": idx[:N_SEL], "eval": idx[N_SEL:N_SEL + N_EVAL]}
    print(f"{len(t)} graphs with >= {MIN_Q} questions; selection {N_SEL}, evaluation {N_EVAL}")
    z = zipfile.ZipFile(io.BufferedReader(HttpRange(ZIP_URL), buffer_size=1 << 20))
    names = {os.path.basename(n): n for n in z.namelist() if not n.endswith("/")}
    print(f"img.zip: {len(names)} files")
    for split, ids in pick.items():
        rows, miss = [], 0
        for k, i in enumerate(ids):
            r = t.iloc[i]
            zn = names.get(r.image_file)
            if zn is None:
                miss += 1
                continue
            img = z.read(zn)
            for turn, (q, a) in enumerate(r.q_a_pairs):
                rows.append({"docId": r.id, "turn": turn, "question": q, "answers": [a],
                             "image": {"bytes": img, "path": r.image_file}, "caption": r.caption})
            if (k + 1) % 25 == 0:
                print(f"  {split} {k + 1}/{len(ids)}", flush=True)
        out = os.path.join(ROOT, f"scigraph_{split}.parquet")
        pd.DataFrame(rows).to_parquet(out)
        print(f"{out}: {len(ids) - miss} graphs, {len(rows)} turns, missing images {miss}")


if __name__ == "__main__":
    main()
