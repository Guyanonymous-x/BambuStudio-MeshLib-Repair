# MeshLib Repair for Bambu Studio

**Fix broken models without leaving Bambu Studio.** Right-click an object, choose a repair, and carry on. No exporting,
no other website, no importing it back.

![MeshGuy showing a ball with three holes, each listed in the scan report](docs/images/scan.png)

**[Download the latest version](../../releases/latest)** · Windows 64-bit · Bambu Studio 2.9.2.65 · free for non-commercial use

## What you get

Two new entries in the right-click menu of an object:

| Entry | What it does |
| --- | --- |
| **Auto check and repair** | Repairs the object without questions, then checks the result separately: closed surface, no triangles crossing each other, every edge correct. If it can't be made error free, your object is left as it was and you're told why. Works on several selected objects at once. |
| **Scan object for errors…** | Opens the object in MeshGuy, a full mesh editor, with a list of every fault. Repair everything, one type of fault, or just one hole. **Use in Bambu Studio** puts the result back. Closing the window changes nothing. |

It finds and repairs:

- holes and missing sides
- surfaces that cross themselves, and overlapping pieces
- inside-out pieces and triangles that face the wrong way
- edges shared by more than two triangles
- duplicate, broken, needle-thin and zero-area triangles
- loose crumbs

You decide how: the largest hole to fill, flat or smooth filling, how far the surface may move, whether crumbs are
deleted, whether a rebuild is allowed, and more.

![A harder model with holes, crossings and an inside-out piece](docs/images/mixed-faults.png)

MeshGuy can do more than repair. It also has booleans, cutting and splitting, hollowing and thickening, simplifying,
remeshing and smoothing, a sculpting brush, measuring and comparing, shapes and text, lattices, lithophanes, colours,
point clouds and a G-code viewer. All of it works on the object you opened from Bambu Studio.

Your painted supports stay in place after a repair, and Ctrl+Z in Bambu Studio undoes it.

## Install

**You need**

- Windows 11, 64-bit (Windows 10 should work but hasn't been tried)
- **Bambu Studio 2.9.2.65**, exactly this version (Help > About shows yours). The installer refuses any other version
  and changes nothing.
- The [Microsoft Visual C++ Redistributable](https://aka.ms/vc14/vc_redist.x64.exe) 14.51 or newer (x64). The installer checks this too.
- An internet connection for the setup (about 310 MB) and about 2 GB of free space

**Steps**

1. Close Bambu Studio.
2. Download the zip from the [latest release](../../releases/latest). Right-click it, choose **Properties**, tick
   **Unblock** if it's there, and press OK.
3. Unzip everything into the folder that holds `bambu-studio.exe`. To find it, right-click your Bambu Studio shortcut
   and choose **Open file location**. It's usually `C:\Program Files\Bambu Studio`.
4. Double-click `Install MeshLib repair.bat`. It shows the MeshLib licence. Type `YES` if you accept it, and it
   downloads MeshLib and the other parts.
5. Start Bambu Studio and right-click an object.

The files aren't signed, so Windows may ask whether you trust them. Each release lists the zip's SHA-256 checksum, and
everything here can be [built from source](#build-it-yourself).

**Remove it:** close Bambu Studio and run `Uninstall MeshLib repair.bat`. It puts the original file back.

**After a Bambu Studio update** the two entries are gone, because the update replaces the changed file. You'll need an
add-on version made for the new Bambu Studio.

## Good to know

- A repair makes the model printable. It can't guess what the original looked like: a crumpled patch becomes a
  *valid* crumpled patch, and a large hole gets a plain cover.
- An object made of several parts opens MeshGuy once for each part.
- If you scaled the object in Bambu Studio, MeshGuy shows it at its original size.
- An NVIDIA graphics card is used if you have one. It isn't required.

**What has been tested:** 13 test models with different faults, plus one healthy one, all repaired inside Bambu Studio,
exported and checked again. Sign-in and live printer status work. Slicing three of the models gave the same results as
the original Bambu Studio. Sending a print and colour painting haven't been tested yet, and so far it has only run on one Windows 11 computer, so
[reports](../../issues) are welcome.

## How it works

Bambu Studio's menus can't be extended from outside, so the add-on swaps one file, `BambuStudio.dll`, for a version
compiled with the two entries. The original is kept. The repair itself is a separate program: Bambu Studio writes the
object to a file, starts it, and reads the result back. MeshLib isn't linked into Bambu Studio, and if you remove the
repair program, Bambu Studio behaves as before.

| Folder | What's in it |
| --- | --- |
| `patches/` | the complete change to Bambu Studio's source |
| `repair/` | the repair program: engine, scan report and MeshGuy (Python) |
| `addon/` | the installer and uninstaller |
| `tests/` | tests for the engine, window, hand-off and installer; `make_models.py` makes the broken test models |
| `build.ps1`, `package.py` | compile the changed Bambu Studio and put a release together |

## Build it yourself

```
git clone --depth 1 --branch v02.09.02.65 https://github.com/bambulab/BambuStudio.git source
git -C source apply ../patches/v02.09.02.65.patch
powershell -ExecutionPolicy Bypass -File build.ps1 -Step deps
powershell -ExecutionPolicy Bypass -File build.ps1 -Step app
python package.py my-version
```

Run this in a copy of this repository. It needs Microsoft C++ Build Tools 2026 with CMake and a Windows SDK, and a
portable Strawberry Perl in `tools/perl`. The first build can take a few hours.

## Licences

**This is an unofficial project. It isn't made, supported or endorsed by Bambu Lab or by the makers of MeshLib.**
Their names are used only to say what it works with.

- **This repository and the changed `BambuStudio.dll`:** [GNU AGPL 3.0](LICENSE). Bambu Studio is © Bambu Lab and is based
  on PrusaSlicer by Prusa Research and Slic3r by Alessandro Ranellucci. `BambuStudio.dll` is a modified version of Bambu Studio
  2.9.2.65, changed on 24 December 2026. The source is Bambu Studio's
  [v02.09.02.65](https://github.com/bambulab/BambuStudio/tree/v02.09.02.65) plus the patch in `patches/`.
- **MeshLib is not included.** It belongs to AMV Consulting and has
  [its own licence](https://github.com/MeshInspector/MeshLib/blob/master/LICENSE), which allows **non-commercial and
  educational use only**. The installer shows it and downloads MeshLib from its official package only after you accept.
  For commercial use you need a licence from them.
- **The other downloads** (Python, Qt for Python, VTK, NumPy, SciPy and others) come from python.org and pypi.org under their own licences.

There is no warranty. Keep a copy of models that matter to you.
