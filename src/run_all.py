"""Single reproducible entrypoint for the entire PCD + Classical ML pipeline."""

from __future__ import annotations

import time

from src.download_data import main as download_main
from src.evaluate_robustness import main as robustness_main
from src.train_classify import main as classify_main
from src.train_detect import main as detect_main
from src.visualize import main as visualize_main


def main() -> None:
    t0 = time.perf_counter()
    print("=== [1/5] Downloading & Preparing Datasets ===")
    download_main()

    print("\n=== [2/5] Track A: Image-Level Pothole Screening ===")
    classify_main()

    print("\n=== [3/5] Track B: Patch Verification & Classical Localization ===")
    detect_main()

    print("\n=== [4/5] Domain Degradation Stress Test ===")
    robustness_main()

    print("\n=== [5/5] Generating Figures & Comparison Tables ===")
    visualize_main()

    print(f"\n[ALL DONE] Full classical PCD + ML pipeline completed in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
