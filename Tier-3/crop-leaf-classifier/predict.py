#!/usr/bin/env python3
"""Single-photo inference: ``python predict.py leaf.jpg [--gradcam heatmap.png]``."""

import sys

from leafclassifier.cli import main

if __name__ == "__main__":
    sys.exit(main(["predict", *sys.argv[1:]]))
