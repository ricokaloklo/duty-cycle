import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth

from . import _UP, _DOWN, _UNDEF
from .simulate import MemorylessMarkovChain
from .utils import load_earthquake_catalog

class LocalExternalDisturbance:
    pass

class GlobalExternalDisturbance:
    pass

class PoissonProcessExternalDisturbance(MemorylessMarkovChain):
    """
    If an external disturbance is a Poisson process, then
    it can be modeled as a memoryless Markov chain of Bernoulli trials.

    When the state is _UP, it means that the disturbance has been triggered,
    while _DOWN means no disturbance.
    
    Therefore, the transition probability from _DOWN to _UP
    = rate * dt, where rate is the rate of the Poisson process per unit time
    (per T when duration=1, so that rate * dt = rate / nmax),
    and dt is the time step of the simulation.

    The transition probability from _UP to _DOWN = 1, since we assume
    that the disturbance only lasts for one time step.
    """
    param_names = ["rate"]
    param_labels = [r"$r$"]
    truncate_output: bool = False
    default_initial_state: int = _DOWN

    def transition_prob_utd(self, idx, idx_lastchange, dt, cont_up_time):
        return 1.0

    def transition_prob_dtu(self, idx, idx_lastchange, dt, cont_down_time):
        return self.params["rate"] * self.dt

class TeleseismicActivity(PoissonProcessExternalDisturbance, GlobalExternalDisturbance):
    wave_speed_km_per_dt = np.nan

    def __init__(self, **kwargs):
        if "catalog_path" in kwargs:
            catalog_path = kwargs.pop("catalog_path")
        else:
            catalog_path = None
        super().__init__(**kwargs)

        # Load the earthquake catalog
        if catalog_path is None:
            self.earthquake_catalog = load_earthquake_catalog()
        else:
            self.earthquake_catalog = pd.read_csv(catalog_path)
        self._cache_origin_coords()

    def _cache_origin_coords(self):
        self._origin_lats = self.earthquake_catalog["latitude"].to_numpy()
        self._origin_lons = self.earthquake_catalog["longitude"].to_numpy()
        self._origin_mags = self.earthquake_catalog["mag"].to_numpy() if "mag" in self.earthquake_catalog else None

    def sample_event(self):
        """
        Draw one catalog event (origin and, if available, magnitude) uniformly at random.

        Returns
        -------
        event : dict
            Keys "latitude", "longitude" and "mag" (NaN if the catalog has no magnitudes).
        """
        if getattr(self, "_origin_lats", None) is None:
            self._cache_origin_coords()
        i = self.rng.integers(len(self._origin_lats))
        mag = self._origin_mags[i] if self._origin_mags is not None else np.nan
        return {"latitude": self._origin_lats[i], "longitude": self._origin_lons[i], "mag": mag}

    def event_effects(self, components_coords):
        """
        Draw one disturbance event and decide which components it knocks down, and when.

        Every component is knocked down when the surface wave arrives.

        Parameters
        ----------
        components_coords : dict
            Component name -> (latitude, longitude).

        Returns
        -------
        delays : dict
            Component name -> delay in steps, for the components knocked down.
        """
        event = self.sample_event()
        return self.compute_time_delay_steps((event["latitude"], event["longitude"]), components_coords)

    def sample_origin_coords_from_file(self):
        """
        Draw a random sample of origin coordinates of teleseismic disturbances
        from a pandas DataFrame containing historical earthquake data.

        Parameters
        ----------
        None

        Returns
        -------
        origin : dict
            A sample with keys "latitude" and "longitude".
        """
        if getattr(self, "_origin_lats", None) is None:
            self._cache_origin_coords()
        i = self.rng.integers(len(self._origin_lats))
        return {"latitude": self._origin_lats[i], "longitude": self._origin_lons[i]}

    def compute_time_delay_steps(self, origin_coords, components_coords, speed=None):
        """
        Compute the time delay in number of steps for each component
        based on their geographical coordinates.

        We assume that the seismic wave is a surface wave propagating
        at a constant speed.

        Parameters
        ----------
        origin_coords : tuple
            A tuple of (latitude, longitude) for the origin of the disturbance.
        components_coords : dict
            A dictionary where keys are component names and values are
            tuples of (latitude, longitude) for each component.
        speed : float or None, optional
            The speed of the seismic wave in km per unit time (the unit of
            duration, e.g. km/day if the duration is in days). If None, use
            the default wave speed defined in the class, by default None.

        Returns
        -------
        time_delays : dict
            A dictionary where keys are component names and values are
            the time delay in number of steps for each component.
        """
        if speed is None:
            speed = self.wave_speed_km_per_dt

        time_delays = {}
        for name, coords in components_coords.items():
            distance, _, _ = gps2dist_azimuth(
                origin_coords[0], origin_coords[1],
                coords[0], coords[1]
            )
            time_delay = distance / (speed * 1000) # in whatever unit of dt
            time_delay_steps = int(np.round(time_delay / self.dt))
            time_delays[name] = time_delay_steps
        return time_delays


class MagnitudeDependentTeleseismicActivity(TeleseismicActivity):
    """
    Earthquakes that knock each detector down with a magnitude- and distance-dependent probability.

    Events occur as a Poisson process with the given rate (per unit time) and are drawn
    uniformly from the catalog, so the joint distribution of epicenters and magnitudes is
    that of the catalog (by default all M>=5 events of 2025, about 5.8 per day). An
    event of magnitude M at great-circle distance d from a detector makes it lose lock,
    independently of the other detectors, with probability

        p = sigmoid(a + b_mag * (M - 6) + c_logdist * log10(d / 10^4 km))

    at the arrival of the surface wave. Detectors sharing an event lose lock together,
    which correlates the network.

    The default responses were fitted to O1-O4a lock losses within (-5, +60) minutes
    of the predicted surface-wave arrival (3.5 km/s) of USGS M>=5 events, against a
    time-shifted catalog as background; see the duty-cycle project notes. Detectors
    without a fitted response (e.g. future sites) must be given one explicitly.
    """
    # Fitted (a, b_mag, c_logdist) per detector, all runs pooled
    default_response = {
        "H1": (-1.67, 3.04, -6.44),
        "L1": (0.15, 5.07, -5.25),
        "V1": (-1.34, 6.75, -5.74),
    }
    reference_distance_km = 1e4
    reference_magnitude = 6.0

    def __init__(self, response=None, **kwargs):
        super().__init__(**kwargs)
        self.response = dict(self.default_response)
        if response is not None:
            self.response.update(response)
        if self._origin_mags is None:
            raise ValueError("MagnitudeDependentTeleseismicActivity needs a catalog with a 'mag' column")

    def loss_probability(self, mag, distance_km, component_name):
        """Probability that an event of magnitude mag at distance_km knocks component_name down."""
        if component_name not in self.response:
            raise KeyError(
                f"No earthquake response for {component_name}; pass response={{'{component_name}': (a, b_mag, c_logdist)}}"
            )
        a, b, c = self.response[component_name]
        distance_km = np.maximum(distance_km, 1.0)
        z = a + b * (mag - self.reference_magnitude) + c * np.log10(distance_km / self.reference_distance_km)
        return 1.0 / (1.0 + np.exp(-z))

    def event_effects(self, components_coords):
        event = self.sample_event()
        delays = {}
        for name, coords in components_coords.items():
            distance_m, _, _ = gps2dist_azimuth(event["latitude"], event["longitude"], coords[0], coords[1])
            if self.rng.random() < self.loss_probability(event["mag"], distance_m / 1000, name):
                delays[name] = int(np.round(distance_m / (self.wave_speed_km_per_dt * 1000) / self.dt))
        return delays
