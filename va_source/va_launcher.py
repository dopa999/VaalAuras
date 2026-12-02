"""Find and launch an installed Path of Exile 2 client."""

import os
from pathlib import Path
import subprocess
import sys

from va_watchdog import steam_poe2_install_dirs


STEAM_LAUNCH_URL = "steam://rungameid/2694490"


def launch_poe2():
    if any((folder / "PathOfExileSteam.exe").is_file() for folder in steam_poe2_install_dirs()):
        if sys.platform == "win32":
            os.startfile(STEAM_LAUNCH_URL)
        else:
            subprocess.Popen(["xdg-open", STEAM_LAUNCH_URL])
        return

    if sys.platform == "win32":
        program_roots = (
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("ProgramFiles", r"C:\Program Files"),
        )
        for root in dict.fromkeys(program_roots):
            exe = Path(root) / "Grinding Gear Games/Path of Exile 2/PathOfExile.exe"
            if exe.is_file():
                subprocess.Popen([str(exe)], cwd=exe.parent)
                return

    raise FileNotFoundError("Couldn't find a Steam or standalone installation of Path of Exile 2.")
