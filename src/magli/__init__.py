"""magli (Modelo Aditivo Generalizado Lineal): Pythonic Generalized Additive Models (GAMs).

Choose a backend explicitly via :mod:`magli.wood` (Simon Wood's penalized
regression splines with REML/GCV optimization) or :mod:`magli.eilers`
(Paul Eilers & Brian Marx's P-splines with discrete difference penalties
and shape constraints).
"""

from . import eilers, wood

__version__ = "2.12.3"

__all__ = [
    "__version__",
    "eilers",
    "wood",
]
