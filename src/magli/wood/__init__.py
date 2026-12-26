"""Wood (2011) GAM backend for magli."""

from ._gam import GAMCore
from ._lingam import GammaGAM, InvGaussGAM, LinGAM, LogisticGAM, PoissonGAM
from ._optimizer import fit_wood_engine
from ._smooths import (
    absorb_sum_to_zero_constraint,
    build_smooth_basis,
    predict_smooth_basis,
    rescale_penalty,
)
from ._terms import (
    _WoodFactorTerm,
    _WoodLinearTerm,
    _WoodSplineTerm,
    _WoodTensorTerm,
    instantiate_wood_terms,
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
    "_WoodFactorTerm",
    "_WoodLinearTerm",
    "_WoodSplineTerm",
    "_WoodTensorTerm",
    "absorb_sum_to_zero_constraint",
    "build_smooth_basis",
    "fit_wood_engine",
    "instantiate_wood_terms",
    "predict_smooth_basis",
    "rescale_penalty",
]

