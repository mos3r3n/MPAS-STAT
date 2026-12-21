"""Configuration of the EFSO stage (:class:`EfsoConfig`), loaded from ``configs/efso_input.yaml``."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import yaml

from ..preempt.config import sensor_options


@dataclass
class EfsoConfig:
    """Configuration of one EFSO run: one analysis time, one verification time."""

    # "ensemble": Kalnay et al. (2012); forecast_file holds forecasts started
    #     from the ANALYSIS members, and analysis_obs_files their HofX.
    # "preemptive": forecast_file holds the forecasts started one cycle
    #     EARLIER (the members behind hofx0_<i>); no analysis ensemble needed.
    method: str = "ensemble"

    # "analysis": total energy of the difference from an analysis.
    # "observations": misfit to later observations, weighted by their errors
    #     (Sommer and Weissmann 2016; Hu et al. 2025).
    verify_against: str = "analysis"

    # ---- Model files at the verification time ----
    # With verify_against "observations" only background_forecast is read, for
    # the mean wind (advection_factor) and the level of radiances (ydiag_files).
    forecast_file: str = "mem{:03d}/mpasout.nc"      # member template
    n_member: int = 2
    verification_file: str = "mpas_analysis.nc"      # verifying analysis
    # Mean forecasts from the analysis and from the background: a file, or a
    # member template to average. None: from the members (see the guide).
    analysis_forecast: Optional[str] = None
    background_forecast: Optional[str] = None
    grid_file: str = "mpas_invariant.nc"             # latCell, lonCell, areaCell

    # ---- Observations ----
    obs_files: List[str] = field(default_factory=lambda: ["dbOut/obsout_da_{obs}.h5"])
    analysis_obs_files: Optional[List[str]] = None   # method "ensemble": same order as obs_files
    ydiag_files: Optional[List[str]] = None          # radiances: level of the weighting-function peak
    sensors: Union[List[str], Dict[str, Optional[Dict[str, Any]]]] = field(
        default_factory=lambda: ["sondes", "aircraft", "satwind", "sfc"])

    # ---- Verifying observations (verify_against: observations) ----
    # IODA files valid at the verification time, with the members' HofX of the
    # forecast ensemble that "method" asks for (hofx0_1 ...).
    verify_obs_files: Optional[List[str]] = None
    # Method "ensemble": HofX of the (mean) forecast from the background, for
    # the same observations.
    verify_background_files: Optional[List[str]] = None
    # As sensors; None = the same sensors.
    verify_sensors: Optional[Union[List[str], Dict[str, Optional[Dict[str, Any]]]]] = None
    # "observation": every verifying observation counts the same; "source":
    # every sensor and variable does, however many observations it has.
    verify_weighting: str = "observation"

    # ---- Localization: as in the data assimilation ----
    horizontal_cutoff_km: float = 1000.0
    vertical_cutoff_lnp: float = 1.0
    advection_factor: float = 0.75                   # x mean wind x hours_after_obs
    hours_after_obs: Optional[float] = 6.0
    weight_spacing_km: Optional[float] = None        # None = smallest cutoff / 4
    weight_spacing_lnp: Optional[float] = None

    # ---- Error norm: total energy, averaged over the target ----
    moist_weight: float = 1.0                        # 0 = dry norm
    target_region: Optional[List[float]] = None      # [lat_min, lat_max, lon_min, lon_max]
    target_top_hpa: float = 0.0                      # ignore levels above this pressure

    # ---- Output and run control ----
    output_file: str = "efso.nc"
    summary_file: Optional[str] = None               # CSV by sensor and variable
    n_processes: int = 4                             # per MPI rank
    verbose: bool = True
    overwrite: bool = False

    @classmethod
    def from_yaml(cls, yaml_file: str):
        """Create configuration from YAML file"""
        with open(yaml_file, "r") as f:
            config = cls(**(yaml.safe_load(f) or {}))
        config.validate()
        return config

    def validate(self):
        """Raise ValueError for settings that cannot work."""
        if self.method not in ("ensemble", "preemptive"):
            raise ValueError(f"method must be 'ensemble' or 'preemptive', got {self.method!r}")
        if self.verify_against not in ("analysis", "observations"):
            raise ValueError(f"verify_against must be 'analysis' or 'observations', got {self.verify_against!r}")
        if self.n_member < 2:
            raise ValueError("n_member must be at least 2")
        if self.verify_against == "analysis":
            if self.forecast_file.format(1) == self.forecast_file.format(2):
                raise ValueError("forecast_file must be a member template")
            if self.method == "ensemble" and not self.background_forecast:
                raise ValueError("method 'ensemble' needs background_forecast, the mean forecast from the background")
            if self.method == "ensemble" and self.background_forecast == self.forecast_file:
                raise ValueError("method 'ensemble': background_forecast (from the background) must differ from "
                                 "forecast_file (from the analysis), or the error change is zero")
        else:
            if not self.verify_obs_files:
                raise ValueError("verify_against 'observations' needs verify_obs_files")
            if self.method == "ensemble" and len(self.verify_background_files or []) != len(self.verify_obs_files):
                raise ValueError("method 'ensemble' needs one entry in verify_background_files per entry in "
                                 "verify_obs_files")
            if self.verify_weighting not in ("observation", "source"):
                raise ValueError(f"verify_weighting must be 'observation' or 'source', got {self.verify_weighting!r}")
            if not self.background_forecast and (self.advection_factor or self.ydiag_files):
                raise ValueError("advection_factor and ydiag_files need background_forecast")
            sensor_options(self.verify_sensors or self.sensors)
        if self.method == "ensemble":
            if len(self.analysis_obs_files or []) != len(self.obs_files):
                raise ValueError("method 'ensemble' needs one entry in analysis_obs_files per entry in obs_files")
        if self.ydiag_files and len(self.ydiag_files) != len(self.obs_files):
            raise ValueError("ydiag_files needs one entry per entry in obs_files")
        for key in ("horizontal_cutoff_km", "vertical_cutoff_lnp", "moist_weight", "target_top_hpa"):
            if getattr(self, key) < 0:
                raise ValueError(f"{key} must not be negative")
        if self.advection_factor and self.hours_after_obs is None:
            raise ValueError("advection_factor needs hours_after_obs")
        if self.target_region is not None and len(self.target_region) != 4:
            raise ValueError("target_region must be [lat_min, lat_max, lon_min, lon_max]")
        self.sensor_options()

    def sensor_options(self) -> Dict[str, Dict[str, Any]]:
        """{sensor: overrides}, whichever way ``sensors`` is written."""
        return sensor_options(self.sensors)
