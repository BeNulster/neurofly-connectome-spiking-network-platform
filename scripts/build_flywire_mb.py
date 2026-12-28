"""Rebuild the FlyWire mushroom-body subset shipped in data/.

Usage:
    git clone --depth 1 https://github.com/flyconnectome/flywire_annotations
    git clone --depth 1 https://github.com/philshiu/Drosophila_brain_model
    python scripts/build_flywire_mb.py \
        --annotations flywire_annotations/supplemental_files/Supplemental_file1_neuron_annotations.tsv \
        --connectivity Drosophila_brain_model/Connectivity_783.parquet \
        --out data/flywire_mb_right_783 --side right

Requires pandas and pyarrow (``pip install neurofly[connectome]``).
"""
import argparse
import json

from neurofly.biodata.flywire import build_mb_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--connectivity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", default="right", choices=["left", "right"])
    ap.add_argument("--min-kc-syn-mbon", type=int, default=10)
    a = ap.parse_args()
    summary = build_mb_dataset(a.annotations, a.connectivity, a.out, side=a.side, min_kc_syn_mbon=a.min_kc_syn_mbon)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
