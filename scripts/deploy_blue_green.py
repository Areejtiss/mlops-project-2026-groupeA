"""Blue/Green deployment of a registry version (thin wrapper).

The logic lives in ``crediscore.deploy.blue_green``; this path is the command
the Prefect training flow runs after a promotion.

Usage:
    python scripts/deploy_blue_green.py --version <n>
"""

import sys
from pathlib import Path

try:
    from crediscore.deploy.blue_green import main
except ModuleNotFoundError:  # crediscore not installed: use the repo's src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from crediscore.deploy.blue_green import main

if __name__ == "__main__":
    sys.exit(main())
