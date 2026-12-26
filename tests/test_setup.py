"""Install and remove the add-on in a pretend Bambu Studio folder.  python test_setup.py <release folder> <official folder> <package folder> [refuse|install]

The two parts do not depend on each other and can run side by side."""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from package import ORIGINAL, digest


def main():
    release, official, packages = (os.path.abspath(item) for item in sys.argv[1:4])
    part = sys.argv[4] if len(sys.argv) > 4 else "all"
    bad = []

    def check(name, good, detail=""):
        print("ok  " if good else "FAIL", name, "" if good else detail)
        if not good:
            bad.append(name)

    with tempfile.TemporaryDirectory(dir=os.environ.get("REPAIR_TMP")) as tmp:
        bambu = os.path.join(tmp, "Bambu Prüf (x86) & Co")  # awkward folder names must work
        shutil.copytree(os.path.join(release, "add-on"), bambu)
        shutil.copy2(os.path.join(official, "bambu-studio.exe"), bambu)
        live = os.path.join(bambu, "BambuStudio.dll")
        inner = os.path.join(bambu, "meshlib_repair")
        patched = digest(os.path.join(inner, "patched", "BambuStudio.dll"))

        def setup(action, *more, text=""):
            run = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(inner, "setup.ps1"),
                                  "-Action", action, "-NoPause", "-PackageFolder", packages, *more], capture_output=True, input=text, text=True, errors="replace")
            return run.returncode, run.stdout + run.stderr

        if part in ("all", "refuse"):
            with open(live, "wb") as sink:
                sink.write(b"another version")
            code, out = setup("install", "-AcceptMeshLibLicense")
            check("another Bambu version is refused untouched", code == 1 and "only" in out and os.path.getsize(live) == 15, out)
            shutil.copy2(os.path.join(official, "BambuStudio.dll"), live)
            about = os.path.join(inner, "addon.json")
            good = open(about, encoding="utf-8").read()
            with open(about, "w", encoding="utf-8") as sink:
                sink.write(good.replace('"cpp_runtime": "', '"cpp_runtime": "9'))
            code, out = setup("install", "-AcceptMeshLibLicense")
            check("an old Microsoft runtime is refused untouched", code == 1 and "Redistributable" in out and digest(live) == ORIGINAL
                  and not os.path.exists(os.path.join(inner, "runtime")), out)
            with open(about, "w", encoding="utf-8") as sink:
                sink.write(good)
            code, out = setup("install", text="no\n")
            check("without accepting the licence nothing changes", code == 1 and digest(live) == ORIGINAL and not os.path.exists(os.path.join(inner, "runtime")), out)
            check("the licence text is shown", "AMV Consulting" in out, out[:500])
            with open(live, "rb"):  # in use, as when Bambu Studio is open
                code, out = setup("install", "-AcceptMeshLibLicense")
            check("a file in use is not damaged", code == 1 and digest(live) == ORIGINAL and not os.path.exists(live + ".new")
                  and not os.path.exists(os.path.join(inner, "runtime", "ready")), out)
        if part == "refuse":
            print("\nFAILED: " + ", ".join(bad) if bad else "\nALL PASSED")
            return bool(bad)

        shutil.copy2(os.path.join(official, "BambuStudio.dll"), live)
        code, out = setup("install", "-AcceptMeshLibLicense")
        check("install works", code == 0 and digest(live) == patched and os.path.exists(os.path.join(inner, "runtime", "ready")), out)
        check("the original is kept", os.path.exists(os.path.join(inner, "original", "BambuStudio.dll")) and digest(os.path.join(inner, "original", "BambuStudio.dll")) == ORIGINAL)
        check("no leftovers", not any(os.path.exists(os.path.join(inner, item)) for item in ("download", "runtime.new")) and not os.path.exists(live + ".new"))
        run = subprocess.run([os.path.join(inner, "runtime", "python.exe"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_handoff.py")],
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             env={**os.environ, "REPAIR_MAIN": os.path.join(inner, "app", "main.py"), "PYTHONIOENCODING": "utf-8"})
        check("the installed tool answers like Bambu Studio expects", run.returncode == 0 and "ALL PASSED" in run.stdout, run.stdout + run.stderr)
        code, out = setup("install", "-AcceptMeshLibLicense")
        check("installing again is fine", code == 0 and digest(live) == patched, out)
        code, out = setup("uninstall")
        check("uninstall restores the original", code == 0 and digest(live) == ORIGINAL and not os.path.exists(os.path.join(inner, "runtime")), out)
    print("\nFAILED: " + ", ".join(bad) if bad else "\nALL PASSED")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
