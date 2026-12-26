MeshLib repair for Bambu Studio 2.9.2.65 (Windows, 64 bit)
==========================================================

Unofficial. Not made or supported by Bambu Lab or MeshLib.
Help, source and new versions: https://github.com/Guyanonymous-x/BambuStudio-MeshLib-Repair

Install
  1. Close Bambu Studio.
  2. Unzip everything into the folder that holds bambu-studio.exe.
  3. Double-click "Install MeshLib repair.bat". It shows the MeshLib licence and, once you accept it,
     downloads MeshLib, Python and the other libraries (about 310 MB) from pypi.org and python.org.

Needs the Microsoft Visual C++ Redistributable 14.51 or newer (x64). The installer checks this first and tells
you where to get it: https://aka.ms/vc14/vc_redist.x64.exe

Use: right-click a model in Bambu Studio
  Auto check and repair    repairs, then checks the result. If it cannot be made error free, the
                           model is left as it was and you are told why.
  Scan object for errors...
                           opens the object in MeshGuy with a report of every fault. Repair all, one
                           type, or a single hole, crossing or piece, or use any other MeshGuy tool.
                           "Use in Bambu Studio" puts the result back. Closing the window changes nothing.

Remove: "Uninstall MeshLib repair.bat" puts the original BambuStudio.dll back.

Updating Bambu Studio replaces the changed file, which simply removes these menu entries. Each
add-on version fits exactly one Bambu Studio version; the installer refuses any other.

Licences
  BambuStudio.dll is a modified version of Bambu Studio 2.9.2.65, changed on 24 December 2026.
  It and the repair tool: GNU AGPL 3.0, see LICENSE.txt. The complete change is
  in "source changes"; it applies to https://github.com/bambulab/BambuStudio at tag v02.09.02.65.
  MeshLib: (c) AMV Consulting, own licence, free for non-commercial and educational use only. It is
  not included here; the installer gets it from its official source after you accept its licence.
  It runs as a separate program and is not linked into Bambu Studio.
