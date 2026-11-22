import torch
from sbi.utils.user_input_checks_utils import MultipleIndependent
from torch.distributions import Uniform

import duty_cycle
from duty_cycle.utils import LogUniform, detector_coordinates
from duty_cycle.infer import EmbeddingNetworkInference
from duty_cycle.simulate import WeibullVLMC
from duty_cycle.simulate_network import IndependentUpDownSegmentsNetworkSimulator
from duty_cycle.simulate_external import TeleseismicActivity

model_name = "test-WeibullVLMC-Network-MultiComponents-EXP1"

# Set up the network simulator with 3 detectors and teleseismic disturbances
# For now, set dt = 1/nmax such that the total duration is always 1 time unit
simulator = IndependentUpDownSegmentsNetworkSimulator(nmax=1000, truncate_output=False)
simulator.initialize_network(
    components={
        "H1": WeibullVLMC,
        "L1": WeibullVLMC,
        "V1": WeibullVLMC,
    },
    components_coords=detector_coordinates,
)
simulator.initialize_disturbances(
    disturbances={
        "teleseismic": TeleseismicActivity,
    },
    disturbed_components={
        "teleseismic": ["H1", "L1", "V1"],
    },
)
# 3.5 km/s surface wave speed, converted to km/dt (dt = 1 day = 86400 s)
simulator.disturbances["teleseismic"].wave_speed_km_per_dt = 3.5 * 86400

# Set up the prior
# Parameter order follows simulator.param_names:
#   scale_up^H1, shape_up^H1, initial_deadtime_up^H1,
#   scale_down^H1, shape_down^H1, initial_deadtime_down^H1,
#   scale_up^L1, shape_up^L1, initial_deadtime_up^L1,
#   scale_down^L1, shape_down^L1, initial_deadtime_down^L1,
#   scale_up^V1, shape_up^V1, initial_deadtime_up^V1,
#   scale_down^V1, shape_down^V1, initial_deadtime_down^V1,
#   rate^teleseismic
print("param_names:", simulator.param_names)

weibull_prior_dists = [
    LogUniform(torch.tensor([5e-3]), torch.tensor([1.0])),   # scale_up
    LogUniform(torch.tensor([1.0]), torch.tensor([2.5])),    # shape_up (>= 1)
    Uniform(torch.tensor([0.0]), torch.tensor([1e-2])),      # initial_deadtime_up
    LogUniform(torch.tensor([5e-3]), torch.tensor([1.0])),   # scale_down
    LogUniform(torch.tensor([1.0]), torch.tensor([2.5])),    # shape_down (>= 1)
    Uniform(torch.tensor([0.0]), torch.tensor([1e-2])),      # initial_deadtime_down
]

prior_for_sbi = MultipleIndependent(
    dists=[
        *weibull_prior_dists,  # H1
        *weibull_prior_dists,  # L1
        *weibull_prior_dists,  # V1
        LogUniform(torch.tensor([1.0]), torch.tensor([100.0])),  # rate^teleseismic
    ],
)

inference = EmbeddingNetworkInference(
    simulator=simulator,
    prior=prior_for_sbi,
    nrealizations=1_000,
    max_num_segments=500,
    trial_net_output_dim=20,
    trial_net_num_hiddens=64,
    trial_net_num_layers=3,
    embedding_output_dim=20,
    embedding_num_hiddens=100,
    embedding_num_layers=2,
    aggregation_fn="mean",
)

inference.train(
    nsimulation=10_000,
    density_estimator_model="maf",
    device="cuda:0",
    data_device="cpu",
    training_batch_size=256,
    stop_after_epochs=20,
    ncore=16,
)
inference.save_to_file(f"{model_name}.pkl.gz")
