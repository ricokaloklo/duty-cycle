import torch
from sbi.utils.user_input_checks_utils import MultipleIndependent
from torch.distributions import Uniform

import duty_cycle
from duty_cycle.utils import LogUniform
from duty_cycle.infer import EmbeddingNetworkInference
from duty_cycle.simulate import WeibullVLMC
from duty_cycle.simulate_network import IndependentUpDownSegmentsNetworkSimulator

model_name = "test-WeibullVLMC-Network-SingleComponent-EXP2"

# Single-component network (H1 only, no disturbances)
simulator = IndependentUpDownSegmentsNetworkSimulator(nmax=1000, truncate_output=False)
simulator.initialize_network(
    components={
        "H1": WeibullVLMC,
    },
)

# param_names: scale_up^H1, shape_up^H1, initial_deadtime_up^H1,
#              scale_down^H1, shape_down^H1, initial_deadtime_down^H1
print("param_names:", simulator.param_names)

prior_for_sbi = MultipleIndependent(
    dists=[
        LogUniform(torch.tensor([5e-3]), torch.tensor([1.0])),   # scale_up
        LogUniform(torch.tensor([1.0]), torch.tensor([2.5])),    # shape_up (>= 1)
        Uniform(torch.tensor([0.0]), torch.tensor([1e-2])),      # initial_deadtime_up
        LogUniform(torch.tensor([5e-3]), torch.tensor([1.0])),   # scale_down
        LogUniform(torch.tensor([1.0]), torch.tensor([2.5])),    # shape_down (>= 1)
        Uniform(torch.tensor([0.0]), torch.tensor([1e-2])),      # initial_deadtime_down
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
