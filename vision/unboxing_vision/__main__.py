"""命令行入口。"""

from __future__ import annotations

import sys

from unboxing_vision.app.runtime import run


if __name__ == "__main__":
    sys.exit(run())

