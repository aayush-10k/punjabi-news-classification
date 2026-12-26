"""Check Python environment, dependencies, CPU specs, and Gurmukhi fonts."""

import importlib.util
import os
import platform
import sys

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "jupyter",
    "nbconvert",
    "bs4",
    "requests",
    "lxml",
    "joblib",
]

GURMUKHI_FONT_CANDIDATES = [
    "Nirmala UI",
    "Raavi",
    "Noto Sans Gurmukhi",
    "Lohit Gurmukhi",
    "Gurmukhi MN",
]


def main() -> None:
    print("=== Environment Check ===")
    print(f"Python:   {sys.version.split()[0]}")
    print(f"OS:       {platform.platform()}")
    print(f"CPU:      {platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER', 'Unknown')}")
    print(f"Cores:    {os.cpu_count()}")
    print()

    print("=== Packages ===")
    missing = []
    for pkg in REQUIRED_PACKAGES:
        found = importlib.util.find_spec(pkg) is not None
        status = "OK" if found else "MISSING"
        print(f"  {pkg:<12} {status}")
        if not found:
            missing.append(pkg)

    print()
    print("=== Gurmukhi Fonts (Matplotlib) ===")
    try:
        import matplotlib.font_manager as fm

        installed = {f.name for f in fm.fontManager.ttflist}
        found_fonts = [name for name in GURMUKHI_FONT_CANDIDATES if name in installed]
        if found_fonts:
            print(f"  Found: {', '.join(found_fonts)}")
        else:
            print("  WARNING: None of the preferred Gurmukhi fonts were detected.")
    except Exception as exc:
        print(f"  Could not inspect fonts: {exc}")

    if missing:
        print()
        print("Install missing packages with: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
