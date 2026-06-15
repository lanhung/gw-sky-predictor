from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--note", action="store_true", help="Print implementation note.")
    parser.parse_args()
    print(
        "PairSkyOverlapRegressor is available in sky_predictor.pair_overlap. "
        "Wire it to your event feature arrays, sampled pair indices, and target log-overlap labels. "
        "The old gw-catalog end-to-end runner was scripts/experiments/47_ligo_pair_sky_overlap_predictor.py."
    )


if __name__ == "__main__":
    main()
