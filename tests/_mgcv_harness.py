"""Read-only differential validation harness for magli vs R mgcv.

Tests/audits pass identical arrays to Python and R through ``run_r``.  The R
script receives a ``payload`` list parsed from JSON, runs mgcv, and emits one
JSON result on stdout.  ``run_r_raw`` additionally exposes stdout, stderr and
the R exit code so tests can inspect warnings/errors explicitly.
"""

from __future__ import annotations

import base64
import functools
import glob
import json
import os
import shutil
import subprocess
from typing import Any, Dict, Optional

import numpy as np

R_CANDIDATES = [
    shutil.which("Rscript"),
    *sorted(
        glob.glob(r"C:\Program Files\R\R-*\bin\*\Rscript.exe")
        + glob.glob(r"C:\Program Files\R\R-*\bin\Rscript.exe")
        + glob.glob(os.path.expanduser(r"~\AppData\Local\Programs\R\R-*\bin\*\Rscript.exe"))
        + glob.glob(os.path.expanduser(r"~\AppData\Local\Programs\R\R-*\bin\Rscript.exe")),
        reverse=True,
    ),
]
RSCRIPT_PATH = next((p for p in R_CANDIDATES if p and os.path.exists(p)), None)


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Payload is not JSON-serializable: {type(obj).__name__}")


def _r_prelude(payload: Optional[Dict[str, Any]]) -> str:
    if payload is None:
        payload_expr = "list()"
    else:
        encoded = base64.b64encode(
            json.dumps(payload, allow_nan=False, default=_json_default).encode("utf-8")
        ).decode("ascii")
        payload_expr = f'fromJSON(rawToChar(base64_dec("{encoded}")))'
    return (
        "suppressPackageStartupMessages({library(jsonlite); library(mgcv)})\n"
        f"payload <- {payload_expr}\n"
    )


def _parse_json(stdout: str) -> Optional[Any]:
    lines = stdout.strip().splitlines()
    for i in range(len(lines)):
        try:
            return json.loads("\n".join(lines[i:]))
        except Exception:
            continue
    return None


def run_r_raw(
    script: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Run an R script through ``Rscript --vanilla -`` and return raw output."""
    if RSCRIPT_PATH is None:
        raise RuntimeError("Rscript not installed.")
    res = subprocess.run(
        [RSCRIPT_PATH, "--vanilla", "-"],
        input=_r_prelude(payload) + script,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    parsed = _parse_json(res.stdout) if res.returncode == 0 else None
    return {
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "json": parsed,
    }


def run_r(
    script: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    timeout: int = 120,
) -> Any:
    """Run an R script and return the JSON object printed on stdout."""
    res = run_r_raw(script, payload=payload, timeout=timeout)
    if res["returncode"] != 0:
        raise RuntimeError(
            f"Rscript failed (exit {res['returncode']}):\n"
            f"STDOUT:\n{res['stdout']}\nSTDERR:\n{res['stderr']}"
        )
    if res["json"] is None:
        raise RuntimeError(
            "Could not parse JSON from R output:\n"
            f"STDOUT:\n{res['stdout']}\nSTDERR:\n{res['stderr']}"
        )
    return res["json"]


@functools.lru_cache(maxsize=1)
def mgcv_info() -> Dict[str, str]:
    """Return the local R/mgcv/jsonlite versions used as the parity oracle."""
    return run_r(
        """
        cat(toJSON(list(
          r = R.version.string,
          platform = R.version$platform,
          mgcv = as.character(packageVersion("mgcv")),
          jsonlite = as.character(packageVersion("jsonlite"))
        ), auto_unbox = TRUE))
        """
    )
