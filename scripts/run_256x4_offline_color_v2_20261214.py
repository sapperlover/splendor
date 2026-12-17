#!/usr/bin/env python3
"""Train 256x4 color_v2 variant from scratch on p60k R32-R41 100k pool and evaluate against R31."""

from offline_256x4_variants_20261214 import main


if __name__ == "__main__":
    main("color_v2")
