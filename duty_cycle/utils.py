import numpy as np
import pandas as pd
import torch
from torch import distributions as dist
from torch.distributions import constraints
from torch import nn
import os, pathlib
import json
from sbi.neural_nets import embedding_nets

from . import _UP, _DOWN

def load_detector_coordinates():
    det_locs_json_path = os.path.join(
        pathlib.Path(__file__).resolve().parent,
        "data/",
        "detector_loc.json"
    )
    det_locs_list = json.load(open(det_locs_json_path, "r"))
    det_locs = {}
    for det in det_locs_list:
        det_locs[det["name"]] = det["location"]

    return det_locs

detector_coordinates = load_detector_coordinates()

def load_earthquake_catalog():
    eq_catalog_csv_path = os.path.join(
        pathlib.Path(__file__).resolve().parent,
        "data/",
        "USGS_EarthquakeCatalogFrom2025_MagnAbove5.csv"
    )
    eq_catalog = pd.read_csv(eq_catalog_csv_path)
    return eq_catalog

# From https://github.com/pytorch/pytorch/issues/11412
class LogUniform(dist.TransformedDistribution):
    arg_constraints = {
        "low": constraints.dependent,
        "high": constraints.dependent,
    }

    def __init__(self, low, high):
        if type(low) is not torch.Tensor:
            low = torch.tensor(low)
        if type(high) is not torch.Tensor:
            high = torch.tensor(high)

        self.low = low
        self.high = high

        super(LogUniform, self).__init__(
            dist.Uniform(
                self.low.log(),
                self.high.log()
            ),
            dist.ExpTransform()
        )

    @constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self):
        return constraints.interval(self.low, self.high)

def find_contiguous_up_and_down_segments(bit_ts):
    """
    Find contiguous UP and DOWN segments in the simulation output.

    Parameters
    ----------
    bit_ts : array_like
        A time series of 'bits' of UP and DOWN as an array.
    
    Returns
    -------
    cont_up_segments : list
        A list of lists where each sublist contains the start and end indices of a contiguous UP segment.
    cont_down_segments : list
        A list of lists where each sublist contains the start and end indices of a contiguous DOWN segment.
    """
    cont_up_segments = []
    cont_down_segments = []

    _idx = 0 # A flag
    was_up = True

    # Loop over the simulation output one-by-one
    for idx in range(len(bit_ts)):
        if bit_ts[idx] == _UP:
            if not was_up:
                # The detector was DOWN in the previous time step
                cont_down_segments.append([_idx, idx-1])
                _idx = idx # Move the flag to the current index
                was_up = True
        else:
            if was_up:
                # The detector was UP in the previous time step
                cont_up_segments.append([_idx, idx-1])
                _idx = idx # Move the flag to the current index
                was_up = False

    # Append the last segment
    if was_up:
        cont_up_segments.append([_idx, len(bit_ts)-1])
    else:
        cont_down_segments.append([_idx, len(bit_ts)-1])

    return cont_up_segments, cont_down_segments

def generate_state_bit_timeseries_from_dataframe(df, state, start_time=None, end_time=None, dt=1):
    """
    Generate a time series of UP and DOWN states from a dataframe.

    Parameters
    ----------
    df: pandas.DataFrame
        A dataframe containing the start and end times of UP and DOWN states.
    state: int
        The state to generate the time series for. Must be either _UP or _DOWN.
    start_time: float, optional
        The start time of the time series. If None, the start time of the dataframe is used.
    end_time: float, optional
        The end time of the time series. If None, the end time of the dataframe is used.
    dt: float, optional
        The time step of the time series.
    
    Returns
    -------
    output : array_like
        The time series of UP and DOWN states.
    """
    assert state in [_UP, _DOWN], "state must be either _UP or _DOWN"
    rev_state = _DOWN if state == _UP else _UP

    if start_time is None:
        start_time = df.iloc[0]["start_time"] # Start time for the entire dataframe
    if end_time is None:
        end_time = df.iloc[-1]["end_time"] # End time for the entire dataframe

    output = np.ones(int((end_time - start_time)/dt)+1)*rev_state
    start_idx = df[df["start_time"] >= start_time].index[0]
    end_idx = df[df["end_time"] <= end_time].index[-1]

    for i in range(start_idx, end_idx+1):
        _st_idx = int((df.iloc[i]["start_time"]-start_time)/dt)
        _et_idx = int((df.iloc[i]["end_time"]-start_time)/dt)+1
        output[_st_idx:_et_idx] = state

    return output

def convert_start_end_indices_to_duration(start_idx, end_idx, dt):
    """
    Convert a start and end index to a duration.

    Parameters
    ----------
    start_idx : int
        The start index.
    end_idx : int
        The end index.
    dt : float
        The time step.
    
    Returns
    -------
    output : float
        The duration.
    """
    return (end_idx-start_idx)*dt

def calculate_duty_factor(bit_ts):
    """
    Calculate the duty factor from a time series of UP and DOWN states.

    Parameters
    ----------
    bit_ts : array_like
        A time series of 'bits' of UP and DOWN as an array.
    Returns
    -------
    duty_factor : float
        The duty factor, defined as the fraction of time the detector is UP.
    """
    return len(bit_ts[bit_ts == _UP])/len(bit_ts)

def convert_state_bit_timeseries_to_duty_cycle_timeseries(bit_ts):
    """
    Convert a time series of UP and DOWN states to a time series of duty factors.

    Parameters
    ----------
    bit_ts : array_like
        A time series of 'bits' of UP and DOWN as an array.
    Returns
    -------
    duty_cycle_ts : array_like
        A time series of duty factors, where the duty factor at each time step is calculated from
        the time series of UP and DOWN states up to that time step.
    """
    return [calculate_duty_factor(bit_ts[:i+1]) for i in range(len(bit_ts))]

def convert_duty_cycle_timeseries_to_state_bit_timeseries(duty_cycle_ts):
    """
    Convert a time series of duty factors to a time series of UP and DOWN states.

    Parameters
    ----------
    duty_cycle_ts : array_like
        A time series of duty factors, where the duty factor at each time step is calculated from
        the time series of UP and DOWN states up to that time step.
    
    Returns
    -------
    state_bit_ts : array_like
        A time series of 'bits' of UP and DOWN as an array, where the state
        at each time step is determined by whether the duty factor at that time step is greater than
        or equal to the duty factor at the previous time step (UP) or not (DOWN).
    """
    state_bit_ts = np.ones_like(duty_cycle_ts)*_DOWN
    # For the first time step, it is UP when the duty cycle is 1, and DOWN otherwise
    state_bit_ts[0] = _UP if duty_cycle_ts[0] == 1 else _DOWN
    # For the subsequent time steps, it is UP when the duty cycle is greater than or equal to
    # the previous time step, and DOWN otherwise
    for i in range(1, len(duty_cycle_ts)):
        state_bit_ts[i] = _UP if duty_cycle_ts[i] >= duty_cycle_ts[i-1] else _DOWN

    return state_bit_ts

# Define aliases for the above functions, so that duty factor and duty cycle can be used interchangeably
calculate_duty_cycle = calculate_duty_factor
convert_state_bit_timeseries_to_duty_factor_timeseries = convert_state_bit_timeseries_to_duty_cycle_timeseries
convert_duty_factor_timeseries_to_state_bit_timeseries = convert_duty_cycle_timeseries_to_state_bit_timeseries
