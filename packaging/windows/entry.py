"""What the frozen Cagentic.exe runs. Kept outside the package so PyInstaller has a script to
start from; everything real is in cagentic/desktop.py."""

import sys

from cagentic.desktop import main

if __name__ == "__main__":
    sys.exit(main())
