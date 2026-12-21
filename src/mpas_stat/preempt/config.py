"""Configuration of the preemptive-forecast stage (:class:`PreemptConfig`), loaded from ``configs/preempt_input.yaml``."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import yaml

#: Raw MPAS fields updated when ``variables`` is not set (those present in
#: the forecast files). They are the inputs of the model-space statistics.
DEFAULT_VARIABLES = [
    "uReconstructZonal", "uReconstructMeridional", "theta", "qv",
    "pressure", "pressure_p",
    "u10", "v10", "t2m", "q2", "surface_pressure",
]

_SENSOR_KEYS = {"variables", "horizontal_cutoff_km", "vertical_cutoff_lnp"}


def sensor_options(sensors) -> Dict[str, Dict[str, Any]]:
    """{sensor: overrides} from a list of names or a mapping."""
    options = ({name: dict(value or {}) for name, value in sensors.items()} if isinstance(sensors, dict)
               else {name: {} for name in sensors})
    for name, value in options.items():
        unknown = set(value) - _SENSOR_KEYS
        if unknown:
            raise ValueError(f"Unknown option(s) for sensor {name}: {sorted(unknown)}")
    return options


@dataclass
class PreemptConfig:
    """Configuration of one preemptive update: one ensemble, one valid time."""

    # ---- Files (member templates use {:03d}, as in the model statistics) ----
    forecast_file: str = "mem{:03d}/mpasout.nc"
    output_file: str = "preempt/mem{:03d}/mpasout.nc"
    grid_file: str = "mpas_init.nc"          # latCell, lonCell
    n_member: int = 2

    # Optional deterministic forecast, updated with the ensemble-mean
    # increment (the original form of Etherton 2007).
    control_file: Optional[str] = None
    control_output_file: Optional[str] = None

    # ---- Observations ----
    # IODA ensemble-DA files with hofx0_1 ... hofx0_<n_member>; "{obs}" is
    # replaced by the sensor name.
    obs_files: List[str] = field(default_factory=lambda: ["dbOut/obsout_da_{obs}.h5"])
    # List of sensor names, or a mapping {sensor: {variables, horizontal_cutoff_km,
    # vertical_cutoff_lnp}} overriding the settings below for that sensor.
    sensors: Union[List[str], Dict[str, Optional[Dict[str, Any]]]] = field(
        default_factory=lambda: ["sondes", "aircraft", "satwind", "sfc"])

    # ---- Update ----
    variables: Optional[List[str]] = None    # raw MPAS names; None = DEFAULT_VARIABLES
    update: str = "ensemble"                 # "ensemble": mean and perturbations; "mean": mean only
    rtpp: float = 0.0                        # relaxation of the perturbations to the prior, 0..1
    rtbf: float = 0.0                        # relaxation of the whole update to the original forecast, 0..1

    # Observation influence s, usually lowered with lead time: errors are
    # divided by s, so 1 is the full weight; must be above 0.
    influence: float = 1.0

    # ---- Localization ----
    # "distance": local analyses (LETKF) with Gaspari-Cohn functions;
    # "flow": cubed correlations of the smoothed ensemble (Brook, Bishop and
    #         Protat 2026), one analysis for the whole domain.
    localization: str = "distance"

    # ---- Flow-dependent localization ----
    smoothing_km: float = 100.0              # smoothing scale of the ensemble; 0 = none
    smoothing_epsilon: float = 0.01          # fades the update where the smoothed spread is small

    # ---- Distance localization (the cutoff is where it reaches zero) ----
    horizontal_cutoff_km: float = 500.0      # 0 = none
    vertical_cutoff_lnp: float = 0.6         # in ln(pressure); 0 = none
    # Move the localization upstream by this fraction of the ensemble-mean
    # wind times hours_after_obs. 0 = fixed in space.
    advection_factor: float = 0.0
    hours_after_obs: Optional[float] = None  # forecast valid time minus observation time

    # ---- Weight grid (weights are computed here and interpolated) ----
    weight_spacing_km: Optional[float] = None    # None = smallest horizontal cutoff / 4; 0 = every cell
    weight_spacing_lnp: Optional[float] = None   # None = smallest vertical cutoff / 4

    # ---- Output and run control ----
    obs_summary_file: Optional[str] = None   # CSV: fit to the assimilated observations
    cell_block: int = 5000                  # cells held in memory at a time
    n_processes: int = 4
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
        if self.n_member < 2:
            raise ValueError("n_member must be at least 2: the update uses ensemble covariances")
        for key in ("forecast_file", "output_file"):
            template = getattr(self, key)
            if template.format(1) == template.format(2):
                raise ValueError(f"{key} must be a member template such as mem{{:03d}}/mpasout.nc")
        if self.forecast_file == self.output_file:
            raise ValueError("output_file must differ from forecast_file")
        if bool(self.control_file) != bool(self.control_output_file):
            raise ValueError("control_file and control_output_file must be set together")
        if self.control_file and self.control_file == self.control_output_file:
            raise ValueError("control_output_file must differ from control_file")
        if self.update not in ("ensemble", "mean"):
            raise ValueError(f"update must be 'ensemble' or 'mean', got {self.update!r}")
        if self.localization not in ("distance", "flow"):
            raise ValueError(f"localization must be 'distance' or 'flow', got {self.localization!r}")
        for key in ("rtpp", "rtbf", "influence"):
            if not 0.0 <= getattr(self, key) <= 1.0:
                raise ValueError(f"{key} must be between 0 and 1, got {getattr(self, key)!r}")
        if self.influence == 0.0:
            raise ValueError("influence 0 would leave the forecast unchanged")
        for key in ("horizontal_cutoff_km", "vertical_cutoff_lnp", "hours_after_obs",
                    "weight_spacing_km", "weight_spacing_lnp", "smoothing_km", "smoothing_epsilon"):
            value = getattr(self, key)
            if value is not None and value < 0:
                raise ValueError(f"{key} must not be negative, got {value!r}")
        if self.advection_factor and self.hours_after_obs is None:
            raise ValueError("advection_factor needs hours_after_obs")
        if self.cell_block < 1 or self.n_processes < 1:
            raise ValueError("cell_block and n_processes must be at least 1")
        if not self.obs_files or not self.sensors:
            raise ValueError("obs_files and sensors must not be empty")
        self.sensor_options()

    def sensor_options(self) -> Dict[str, Dict[str, Any]]:
        """{sensor: overrides}, whichever way ``sensors`` is written."""
        return sensor_options(self.sensors)
