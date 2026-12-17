"""
Grapheme-to-phoneme model for words the CMU dictionary lacks: g2p_en's pretrained seq2seq GRU
(trained on CMU, so it outputs the same ARPAbet phones), run on batches of words with numpy.

The weights are read from the installed package rather than through `import g2p_en`, which
downloads NLTK data that is only needed for whole sentences (POS tags for homographs).

Usage:
  uv run g2p.py tryna shawty alriiight      # show predictions
  uv run g2p.py --check                     # word accuracy on held-in CMU words, a sanity check
"""

import argparse
import importlib.util
import random
from pathlib import Path

import numpy as np

GRAPHEMES = ["<pad>", "<unk>", "</s>"] + list("abcdefghijklmnopqrstuvwxyz")
PHONEMES = ["<pad>", "<unk>", "<s>", "</s>",
            "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2",
            "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2",
            "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH", "IH0", "IH1", "IH2", "IY0",
            "IY1", "IY2", "JH", "K", "L", "M", "N", "NG", "OW0", "OW1", "OW2", "OY0", "OY1", "OY2",
            "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW", "UW0", "UW1", "UW2", "V", "W",
            "Y", "Z", "ZH"]
G_ID = {g: i for i, g in enumerate(GRAPHEMES)}
UNK, END_G = G_ID["<unk>"], G_ID["</s>"]
START, END = PHONEMES.index("<s>"), PHONEMES.index("</s>")
MAX_PHONES = 20
BATCH = 4096


def _load() -> dict[str, np.ndarray]:
    package = Path(importlib.util.find_spec("g2p_en").submodule_search_locations[0])
    with np.load(package / "checkpoint20.npz") as f:
        return {k: f[k].astype(np.float32) for k in f.files}


W = _load()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _cell(x: np.ndarray, h: np.ndarray, part: str) -> np.ndarray:
    """One GRU step for a batch (PyTorch gate layout: reset, update, new)."""
    gi = x @ W[f"{part}_w_ih"].T + W[f"{part}_b_ih"]
    gh = h @ W[f"{part}_w_hh"].T + W[f"{part}_b_hh"]
    n = gi.shape[1] // 3
    r = _sigmoid(gi[:, :n] + gh[:, :n])
    z = _sigmoid(gi[:, n:2 * n] + gh[:, n:2 * n])
    candidate = np.tanh(gi[:, 2 * n:] + r * gh[:, 2 * n:])
    return (1 - z) * candidate + z * h


def _predict_batch(words: list[str]) -> list[tuple[str, ...]]:
    lengths = np.array([len(w) + 1 for w in words])            # + </s>
    ids = np.zeros((len(words), lengths.max()), dtype=np.int64)
    for i, w in enumerate(words):
        ids[i, :len(w) + 1] = [G_ID.get(c, UNK) for c in w] + [END_G]
    h = np.zeros((len(words), W["enc_w_hh"].shape[1]), dtype=np.float32)
    for t in range(ids.shape[1]):
        h = np.where((t < lengths)[:, None], _cell(W["enc_emb"][ids[:, t]], h, "enc"), h)

    x = np.repeat(W["dec_emb"][[START]], len(words), axis=0)
    preds = np.full((len(words), MAX_PHONES), END)
    done = np.zeros(len(words), dtype=bool)
    for t in range(MAX_PHONES):
        h = _cell(x, h, "dec")
        pred = (h @ W["fc_w"].T + W["fc_b"]).argmax(axis=1)
        done |= pred == END
        preds[~done, t] = pred[~done]
        if done.all():
            break
        x = W["dec_emb"][pred]
    return [tuple(PHONEMES[p] for p in row if p != END) for row in preds]


def predict(words: list[str]) -> list[tuple[str, ...]]:
    """ARPAbet phones (with stress digits) for each lowercase word, batched by length."""
    order = sorted(range(len(words)), key=lambda i: len(words[i]))
    out: list[tuple[str, ...]] = [()] * len(words)
    for first in range(0, len(order), BATCH):
        chunk = order[first:first + BATCH]
        for i, phones in zip(chunk, _predict_batch([words[i] for i in chunk])):
            out[i] = phones
    return out


def check(n: int = 5000):
    """Exact-match rate against CMU's first pronunciation, stress ignored. These words were in the
    model's training data, so this only shows the conversion runs correctly, not OOV accuracy."""
    import cmudict
    from phonemes import STRESS_RE
    cmu = cmudict.dict()
    sample = random.Random(0).sample(sorted(w for w in cmu if w.isalpha()), n)
    strip = lambda phones: [STRESS_RE.sub("", p) for p in phones]
    hits = sum(strip(p) == strip(cmu[w][0]) for w, p in zip(sample, predict(sample)))
    print(f"{hits}/{n} = {hits / n:.1%} exact (stress ignored)")


def main():
    parser = argparse.ArgumentParser(description="Batched g2p_en predictions.")
    parser.add_argument("words", nargs="*")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    for w, phones in zip(args.words, predict([w.lower() for w in args.words])):
        print(f"{w:<16} {' '.join(phones)}")


if __name__ == "__main__":
    main()
