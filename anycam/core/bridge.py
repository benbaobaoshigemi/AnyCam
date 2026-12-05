"""Same-calibrator dual-DCP bridge: RealSensor RAW -> linear ProPhoto D50 -> VirtualSensor RAW.

Both ends are Adobe Standard profiles meeting at one scene white: the RealSensor ForwardMatrix +
HueSatMap map the frame into ProPhoto D50, and the target HueSatMap + ForwardMatrix are inverted
into the VirtualSensor RAW. ProfileToneCurve is never used.
"""
from dataclasses import dataclass

import numpy as np
import torch

from .dcp import DcpProfile
from .gpu import apply_hsm_t, as_t, build_inv_hsm_t, inverse_hsm_t


@dataclass(frozen=True)
class RealSensor:
    """Physical source camera sensor described by its Adobe Standard profile and shot metadata."""

    profile: DcpProfile
    neutral: np.ndarray | None = None
    base_ev: float = 0.0
    name: str = ""


@dataclass(frozen=True)
class VirtualSensor:
    """Target virtual sensor synthesized from a RealSensor RAW via DualDcpBridge."""

    profile: DcpProfile
    name: str = ""
    baseline_ev: float = 0.0
    white_level: float = 1.0


class DualDcpBridge:
    """Transforms linear RealSensor RAW into VirtualSensor RAW through ProPhoto D50."""

    def __init__(self, src: DcpProfile | RealSensor, dst: DcpProfile | VirtualSensor,
                 white_xyz: np.ndarray, k: float, use_hsm: bool, dev: torch.device,
                 inverse: str = "table", rounds: int = 24):
        """inverse='table' uses the precomputed inverse HueSatMap (full frames);
        inverse='iterate' runs `rounds` plain fixed-point steps (AWB window sampling)."""
        src_prof = src.profile if isinstance(src, RealSensor) else src
        dst_prof = dst.profile if isinstance(dst, VirtualSensor) else dst
        self.real_sensor = src if isinstance(src, RealSensor) else RealSensor(src_prof, name=src_prof.name)
        self.virtual_sensor = dst if isinstance(dst, VirtualSensor) else VirtualSensor(dst_prof, name=dst_prof.name)
        m_to_pp, src_hsm, self.src_srgb = src_prof.to_scene_params(white_xyz)
        m_from_pp, dst_hsm, self.dst_srgb = dst_prof.from_scene_params(white_xyz)
        self.m_to_pp_t = as_t(m_to_pp, dev).T.contiguous()
        self.m_from_pp_t = as_t(m_from_pp, dev).T.contiguous()
        self.src_hsm_t = as_t(src_hsm, dev) if (use_hsm and src_hsm is not None) else None
        self.dst_hsm_t = as_t(dst_hsm, dev) if (use_hsm and dst_hsm is not None) else None
        self.inv_t = build_inv_hsm_t(self.dst_hsm_t) if (self.dst_hsm_t is not None and inverse == "table") else None
        self.rounds = rounds
        self.k = float(k)

    def __call__(self, c: torch.Tensor) -> torch.Tensor:
        """RealSensor camera RGB (N, 3) -> VirtualSensor RAW (N, 3), exposure-bridged by k (not yet white balanced)."""
        pp = torch.clamp(c @ self.m_to_pp_t, min=0.0)
        if self.src_hsm_t is not None:
            pp = apply_hsm_t(pp, self.src_hsm_t, srgb_encoded=self.src_srgb)
        if self.dst_hsm_t is not None:
            if self.inv_t is not None:
                pp = inverse_hsm_t(pp, self.dst_hsm_t, inv_table=self.inv_t, srgb_encoded=self.dst_srgb)
            else:
                pp = inverse_hsm_t(pp, self.dst_hsm_t, rounds=self.rounds, srgb_encoded=self.dst_srgb)
        return (pp @ self.m_from_pp_t) * self.k
