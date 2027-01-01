"""Fit one of designs.py's sets with the installed hgam.

python fit_hgam.py SET.json OUT.json [WORKERS]        set OPENBLAS_NUM_THREADS=1

For 0.6.0 against 0.6.1, run it once with each version (PYTHONPATH=<a checkout of the tag>/src).
"""

import json
import sys
import warnings
from multiprocessing import Pool

import numpy as np

import hgam


def one(design):
    data = {k: np.array(v, float) for k, v in design["data"].items()}
    data |= {k: np.array(v) for k, v in design["factors"].items()}
    out = {"id": design["id"]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            formula, family = (design[k].replace("'", '"') for k in ("formula", "family"))
            fit = hgam.gam(formula, data, family, method="REML")
            eta, se = fit.predict(data, se_fit=True)
            out |= {
                "p": int(fit.coef_full.size),
                "eta": eta.tolist(),
                "se": se.tolist(),
                "left": float(eta.size - fit.edf_total),
                "log10_sp": fit.log_lambda.tolist(),
                "reml": float(fit.reml_score),
            }
        except Exception as error:  # an error is a result here
            out["error"] = f"{type(error).__name__}: {error}"
    # HgamInterpolationWarning is the finding's outcome, so it does not count as a warning a fit already gave.
    out["warnings"] = sorted(
        {str(w.message) for w in caught if w.category.__name__ != "HgamInterpolationWarning"}
    )
    return out


if __name__ == "__main__":
    with open(sys.argv[1]) as fh:
        designs = json.load(fh)
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as pool:
        fits = pool.map(one, designs, chunksize=4)
    with open(sys.argv[2], "w") as fh:
        json.dump({"hgam": hgam.__version__, "fits": fits}, fh)
