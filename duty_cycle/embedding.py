import numpy as np
import torch

from . import _UP, _DOWN
from .utils import (
    find_contiguous_up_and_down_segments,
    convert_start_end_indices_to_duration,
)


def extract_segment_features_from_state_arrays(simulation_output, component_names, dt):
    """
    Extract segment features from state time series arrays.

    Parameters
    ----------
    simulation_output : dict
        A dictionary mapping component names to state arrays (int arrays of _UP/_DOWN).
        Extra keys (e.g., disturbance names) are silently ignored.
    component_names : list of str
        Canonical ordered list of component names. Defines the one-hot encoding.
    dt : float
        Time step for converting indices to durations and start times.

    Returns
    -------
    features : np.ndarray
        Array of shape (n_segments, len(component_names) + 3) with columns
        [start_time, duration, segment_type, component_one_hot...].
    """
    n_components = len(component_names)
    feature_dim = n_components + 3
    segments = []

    for comp_idx, name in enumerate(component_names):
        state_array = simulation_output[name]
        up_segs, down_segs = find_contiguous_up_and_down_segments(state_array)

        one_hot = np.zeros(n_components)
        one_hot[comp_idx] = 1.0

        for start_idx, end_idx in up_segs:
            start_time = start_idx * dt
            duration = convert_start_end_indices_to_duration(start_idx, end_idx, dt)
            feature = np.concatenate(([start_time, duration, 1.0], one_hot))
            segments.append(feature)

        for start_idx, end_idx in down_segs:
            start_time = start_idx * dt
            duration = convert_start_end_indices_to_duration(start_idx, end_idx, dt)
            feature = np.concatenate(([start_time, duration, 0.0], one_hot))
            segments.append(feature)

    if len(segments) == 0:
        return np.empty((0, feature_dim))

    return np.array(segments)


def extract_segment_features_from_segment_tuples(observations, component_names):
    """
    Extract segment features from pre-extracted segment duration tuples.

    Since only durations are available (no index information), start_time is set to 0.0.

    Parameters
    ----------
    observations : dict
        A dictionary mapping component names to tuples of (cont_up_times, cont_down_times).
    component_names : list of str
        Canonical ordered list of component names. Defines the one-hot encoding.

    Returns
    -------
    features : np.ndarray
        Array of shape (n_segments, len(component_names) + 3) with columns
        [start_time, duration, segment_type, component_one_hot...].
    """
    n_components = len(component_names)
    feature_dim = n_components + 3
    segments = []

    for comp_idx, name in enumerate(component_names):
        cont_up_times, cont_down_times = observations[name]

        one_hot = np.zeros(n_components)
        one_hot[comp_idx] = 1.0

        for duration in cont_up_times:
            feature = np.concatenate(([0.0, float(duration), 1.0], one_hot))
            segments.append(feature)

        for duration in cont_down_times:
            feature = np.concatenate(([0.0, float(duration), 0.0], one_hot))
            segments.append(feature)

    if len(segments) == 0:
        return np.empty((0, feature_dim))

    return np.array(segments)


def _is_state_array_format(observations, component_names):
    """Check if observations are in state-array format vs segment-tuple format."""
    first_key = component_names[0]
    if first_key not in observations:
        raise KeyError(f"Component '{first_key}' not found in observations. "
                       f"Available keys: {list(observations.keys())}")
    val = observations[first_key]
    # State arrays are 1D numpy arrays; segment tuples are (list/array, list/array) pairs
    if isinstance(val, np.ndarray) and val.ndim == 1:
        return True
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return False
    raise TypeError(
        f"Cannot determine observation format for component '{first_key}'. "
        f"Expected a 1D numpy array (state time series) or a tuple of "
        f"(cont_up_times, cont_down_times). Got {type(val)}."
    )


def extract_segment_features(observations, component_names, dt):
    """
    Extract segment features from observations, auto-detecting the format.

    Parameters
    ----------
    observations : dict
        Either {component_name: state_array} or {component_name: (cont_up_times, cont_down_times)}.
    component_names : list of str
        Canonical ordered list of component names.
    dt : float
        Time step (used only for state-array format).

    Returns
    -------
    features : np.ndarray
        Array of shape (n_segments, len(component_names) + 3).
    """
    if _is_state_array_format(observations, component_names):
        return extract_segment_features_from_state_arrays(observations, component_names, dt)
    else:
        return extract_segment_features_from_segment_tuples(observations, component_names)


def pad_features_to_tensor(features_list, max_num_segments):
    """
    Pad a list of variable-length feature arrays into a single NaN-padded tensor.

    Parameters
    ----------
    features_list : list of np.ndarray
        Each element has shape (n_segments_i, feature_dim).
    max_num_segments : int
        The padding dimension. Arrays longer than this are truncated.

    Returns
    -------
    tensor : torch.Tensor
        Shape (batch_size, max_num_segments, feature_dim), dtype float32, NaN-padded.
    """
    feature_dim = features_list[0].shape[1]
    batch_size = len(features_list)
    result = np.full((batch_size, max_num_segments, feature_dim), np.nan)

    for i, features in enumerate(features_list):
        n = min(len(features), max_num_segments)
        result[i, :n, :] = features[:n]

    return torch.tensor(result, dtype=torch.float32)
