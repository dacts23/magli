"""Eilers & Marx (1996) P-spline GAM backend for magli."""

from ._gam import GAMCore
from ._lingam import GammaGAM, InvGaussGAM, LinGAM, LogisticGAM, PoissonGAM
from ._solver import solve_pirls
from ._terms import (
    _FactorTerm,
    _LinearTerm,
    _SplineTerm,
    _TensorTerm,
    _Term,
    instantiate_terms,
)

GAM = LinGAM

__all__ = [
    "GAM",
    "GAMCore",
    "GammaGAM",
    "InvGaussGAM",
    "LinGAM",
    "LogisticGAM",
    "PoissonGAM",
    "_FactorTerm",
    "_LinearTerm",
    "_SplineTerm",
    "_TensorTerm",
    "_Term",
    "instantiate_terms",
    "solve_pirls",
]

