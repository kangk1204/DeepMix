"""
DeepMix v3: Per-exposure gated autoencoder with FT-Transformer-style encoder.

Architecture:
  X → ExposureSubnetBank → H (per-exposure embeddings)
  H → FeatureGateModule → H_gated → FTEncoder → PredictionHead (Y_hat)
                                       ↑
                                       gate_bias = log(gates) on attn keys
  H (ungated) → ReconstructionHead → X_hat

Loss: α·L_prediction + β·L_reconstruction + λ·L_sparsity + γ·L_bimodal

High-level API:
  from deepmix.api import DeepMixSOTA

Low-level modules:
  from deepmix import DeepMix, FeatureGateModule, FTEncoder, ...
"""

from .api import DeepMixSOTA
from .model.attention import AttentionInteraction
from .model.deepmix import DeepMix
from .model.exposure_subnet import ExposureSubnet, ExposureSubnetBank
from .model.ft_encoder import FTEncoder, FTEncoderBlock
from .model.gates import FeatureGateModule
from .model.heads import PredictionHead, ReconstructionHead
from .model.interaction import InteractionNetwork

__version__ = "3.0.0"
__all__ = [
    "AttentionInteraction",
    "DeepMix",
    "DeepMixSOTA",
    "ExposureSubnet",
    "ExposureSubnetBank",
    "FTEncoder",
    "FTEncoderBlock",
    "FeatureGateModule",
    "InteractionNetwork",
    "PredictionHead",
    "ReconstructionHead",
]
