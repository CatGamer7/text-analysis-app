"""One-click master build script for both Backend and Desktop Frontend."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.resolve()
FRONTEND_DIR = ROOT_DIR / "frontend"


def main():
    npm = shutil.which("npm.cmd")
    if not npm:
        sys.exit("Install Node.js and add npm.cmd to PATH before building the Windows installer.")
    print("=" * 60)
    print(" [1/2] Building Backend Distribution (PyInstaller)")
    print("=" * 60)
    spec_path = ROOT_DIR / "packaging" / "backend.spec"
    py_cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        str(spec_path)
    ]
    res_be = subprocess.run(py_cmd, cwd=str(ROOT_DIR))
    if res_be.returncode != 0:
        print("[!] Backend build failed!")
        sys.exit(res_be.returncode)

    print("\n" + "=" * 60)
    print(" [2/2] Packaging Desktop Application (Electron)")
    print("=" * 60)
    res_fe = subprocess.run([npm, "run", "dist:win"], cwd=str(FRONTEND_DIR))
    if res_fe.returncode != 0:
        print("[!] Frontend package build failed!")
        sys.exit(res_fe.returncode)

    print("\n" + "=" * 60)
    print(" [OK] Build Complete!")
    print(f" Installer output: {FRONTEND_DIR / 'release'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
