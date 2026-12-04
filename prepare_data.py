"""Decode the raw Proba-V dataset once into a fast .npy cache.

    python prepare_data.py --raw /content/proba-v-dataset --out /content/probav_cache

--raw must contain train/{NIR,RED}/imgset*/ (and optionally test/...), i.e. the
contents of probav_data.zip. Do NOT point it at the min-max-normalised
`processed/` or `dual_sr_dataset/` folders from the old notebook.
"""
import argparse

from dualsr.data import prepare_cache

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="root folder with train/ and test/")
    ap.add_argument("--out", required=True, help="output cache folder")
    ap.add_argument("--top-k", type=int, default=8, help="clearest LR frames kept per scene")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-test", action="store_true")
    a = ap.parse_args()
    prepare_cache(a.raw, a.out, a.top_k, a.val_frac, a.seed, include_test=not a.no_test)
