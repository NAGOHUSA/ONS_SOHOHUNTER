"""Survey connectors. Each returns ExposureMeta lists (plan) and Exposure cutouts (fetch)."""
from .base import Adapter, Exposure, ExposureMeta, SurveyError, SurveyHttp  # noqa: F401
from .irsa_neowise import NeowiseAdapter
from .irsa_ztf import ZtfAdapter
from .mast_panstarrs import PanstarrsAdapter
from .noirlab_legacy import LegacyAdapter

ADAPTERS = {"NEOWISE": NeowiseAdapter, "ZTF": ZtfAdapter, "PS1": PanstarrsAdapter}

__all__ = ["ADAPTERS", "Adapter", "Exposure", "ExposureMeta", "LegacyAdapter", "NeowiseAdapter",
           "PanstarrsAdapter", "SurveyError", "SurveyHttp", "ZtfAdapter"]
