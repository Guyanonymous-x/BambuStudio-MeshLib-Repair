"""Run by the setup: can this computer load every library and really repair a model?"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True


def main():
    import numpy as np

    import engine
    import files  # noqa: F401
    import window  # noqa: F401  (loads MeshGuy, Qt and VTK)

    # a 10 mm cube with one triangle missing and one the wrong way round
    v = np.float32([[x, y, z] for x in (0, 10) for y in (0, 10) for z in (0, 10)])
    f = np.int32([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 7, 5]])
    _, _, rep = engine.auto(v, f, engine.default_settings(), lambda *a: None, lambda: False)
    if not rep["verify"]["ok"] or abs(rep["verify"]["volume"] - 1000) > 0.01:
        print("test repair failed:", rep["verify"])
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    import traceback
    try:
        code = main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        code = 1
    import main as program
    program.leave(code)
