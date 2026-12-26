"""Put a finished version together:  python package.py v1 [--dll path] [--out folder]

Makes releases/<version>/ with the unpacked add-on and the zip for GitHub. MeshLib, Python and the
other libraries are only listed (address and checksum), never included.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
BAMBU = "02.09.02.65"
CPP_RUNTIME = "14.51"  # the compiler version build.ps1 uses; the Microsoft runtime must be at least this new
ORIGINAL = "9f918a948a0590cee425e3f913cc897401656b3c7c4faa89e4d1ec1726cb36bc"  # BambuStudio.dll in the official release
APP = ("main.py", "engine.py", "files.py", "window.py", "report.py", "selftest.py")
FORBIDDEN = ("meshlib", "mrmesh", "pyside", "python3", "vtk")


def digest(path):
    total = hashlib.sha256()
    with open(path, "rb") as source:
        while block := source.read(1 << 20):
            total.update(block)
    return total.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("version")
    ap.add_argument("--dll", default=os.path.join(ROOT, "build", "install", "BambuStudio.dll"))
    ap.add_argument("--out", default=os.path.join(ROOT, "releases"))
    args = ap.parse_args()
    top = os.path.join(args.out, args.version)
    if os.path.exists(top):
        sys.exit(f"{top} exists already - finished versions are never overwritten")
    addon = os.path.join(top, "add-on")
    inner = os.path.join(addon, "meshlib_repair")
    shutil.copytree(os.path.join(ROOT, "addon"), addon, ignore=shutil.ignore_patterns("packages.json"))
    os.makedirs(os.path.join(inner, "app"))
    os.makedirs(os.path.join(inner, "patched"))
    for name in APP:
        shutil.copy2(os.path.join(ROOT, "repair", name), os.path.join(inner, "app", name))
    shutil.copytree(os.path.join(ROOT, "repair", "meshguy"), os.path.join(inner, "app", "meshguy"), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(args.dll, os.path.join(inner, "patched", "BambuStudio.dll"))
    shutil.copy2(os.path.join(ROOT, "LICENSE"), os.path.join(inner, "LICENSE.txt"))
    # the exact change to Bambu Studio travels with the program, as its licence (AGPL-3.0) asks
    shutil.copytree(os.path.join(ROOT, "patches"), os.path.join(inner, "source changes"))
    shutil.copy2(os.path.join(ROOT, "build.ps1"), os.path.join(inner, "source changes", "build.ps1"))
    with open(os.path.join(ROOT, "addon", "packages.json"), encoding="utf-8") as source:
        packages = json.load(source)
    with open(os.path.join(inner, "addon.json"), "w", encoding="utf-8") as sink:
        json.dump({"addon_version": args.version, "bambu_version": BAMBU, "original_sha256": ORIGINAL, "cpp_runtime": CPP_RUNTIME,
                   "patched_sha256": digest(args.dll), "packages": packages}, sink, indent=1)
    archive = os.path.join(top, f"MeshLib-repair-{args.version}-for-BambuStudio-{BAMBU}.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as target:
        for folder, _, names in os.walk(addon):
            for name in names:
                path = os.path.join(folder, name)
                inside = os.path.relpath(path, addon)
                # the licence rule, enforced: nothing of MeshLib or the other downloads may slip in
                if name.lower().endswith((".pyd", ".whl", ".exe")) or (name.lower().endswith(".dll") and name != "BambuStudio.dll") \
                        or name.lower().startswith(FORBIDDEN):
                    sys.exit(f"must not be in the release: {inside}")
                target.write(path, inside)
    print(f"{archive}  {os.path.getsize(archive) / 1e6:.1f} MB")
    print("sha256", digest(archive))


if __name__ == "__main__":
    main()
