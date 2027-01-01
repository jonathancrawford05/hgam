"""Does the REML search of a quiet general design land on a lower score from another starting point?

python other_minima.py polaris_general.json FITS.json OUT.json [WORKERS]     FITS.json from fit_hgam.py

The starts are hgam's own moved in log10(lambda): all up by 3, all down by 2, two alternating patterns
and two random ones.
"""

import json
import sys
import warnings
from multiprocessing import Pool

import numpy as np

import hgam.engine.gam_model as gam_model
from hgam.engine.gam_reml_newton import newton_select_lambdas
from hgam.errors import HgamError
from hgam.frontend.api import gam


class Captured(Exception):
    pass


def search_arguments(design):
    """What ``fit_engine_gam`` would pass to its search: the design, the penalties and the start."""
    data = {k: np.array(v, float) for k, v in design["data"].items()}
    data |= {k: np.array(v) for k, v in design["factors"].items()}
    kept = {}

    def capture(y, x, family, blocks, **kwargs):
        kept.update(args=(y, x, family, blocks), kwargs=kwargs)
        raise Captured

    original, gam_model.newton_select_lambdas = gam_model.newton_select_lambdas, capture
    try:
        formula, family = (design[k].replace("'", '"') for k in ("formula", "family"))
        gam(formula, data, family, method="REML")
    except Captured:
        pass
    finally:
        gam_model.newton_select_lambdas = original
    return kept["args"], kept["kwargs"]


def one(job):
    design, fit = job
    warnings.simplefilter("ignore")
    args, kwargs = search_arguments(design)
    start = kwargs.pop("x0")
    m, rng = start.size, np.random.default_rng(1)
    even = np.arange(m) % 2 == 0
    shifts = {
        "up": np.full(m, 3.0),
        "down": np.full(m, -2.0),
        "up-down": np.where(even, 3.0, -2.0),
        "down-up": np.where(even, -2.0, 3.0),
        "random 1": rng.uniform(-3, 4, m),
        "random 2": rng.uniform(-3, 4, m),
    }
    eta, se, truth = (np.array(v) for v in (fit["eta"], fit["se"], design["truth"]))
    found = {}
    for name, shift in shifts.items():
        try:
            other = newton_select_lambdas(*args, x0=np.clip(start + shift, -7.5, 11.5), **kwargs)
        except (HgamError, np.linalg.LinAlgError, ValueError):
            continue
        moved = args[1] @ other.coef
        found[name] = {
            "reml_change": float(other.reml_score - fit["reml"]),
            "moved_in_se": float(np.max(np.abs(moved - eta) / np.maximum(se, 1e-300))),
            "rmse": float(np.sqrt(np.mean((moved - truth) ** 2))),
        }
    return {"id": design["id"], "rmse": float(np.sqrt(np.mean((eta - truth) ** 2))), "starts": found}


if __name__ == "__main__":
    with open(sys.argv[1]) as fh:
        designs = {d["id"]: d for d in json.load(fh)}
    with open(sys.argv[2]) as fh:
        fits = json.load(fh)["fits"]
    jobs = [(designs[f["id"]], f) for f in fits if f["id"][0] == "G" and "eta" in f and not f["warnings"]]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as pool:
        out = pool.map(one, jobs, chunksize=4)
    with open(sys.argv[3], "w") as fh:
        json.dump(out, fh)
