import gzip
import multiprocessing as mp
import os
import pickle
import numpy as np
import torch
import tqdm
from sbi.inference import infer as sbi_infer
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.neural_nets.embedding_nets import PermutationInvariantEmbedding, FCEmbedding

from .density import (
    make_kdes_from_simulation,
    make_kdes_from_data,
    make_histograms_from_simulation,
    make_histograms_from_data,
)
from .embedding import extract_segment_features, pad_features_to_tensor
from .simulate_network import NetworkSimulator
from .visualize import visualize_posterior


class SimulationBasedInference:
    @classmethod
    def load_from_file(cls, filename):
        open_fn = gzip.open if str(filename).endswith(".gz") else open
        with open_fn(filename, "rb") as f:
            return pickle.load(f)

    def save_to_file(self, filename):
        open_fn = gzip.open if str(filename).endswith(".gz") else open
        with open_fn(filename, "wb") as f:
            pickle.dump(self, f)

    def plot_corner(
        self,
        posterior_samples,
        filename="corner.png",
        use_tex=False,
        truths=None,
    ):
        """
        Make a corner plot of the posterior samples.

        Parameters
        ----------
        posterior_samples : array_like
            The posterior samples.
        filename : str, optional
            The name of the file to save the corner plot to. Default is "corner.png".
        use_tex : bool, optional
            Whether to use TeX for the labels. Default is False.
        truths : array_like, optional
            The true values of the parameters. Default is None.
        
        Returns
        -------
        fig : matplotlib.figure.Figure
            The corner plot.
        """
        fig = visualize_posterior(
            posterior_samples.numpy(),
            labels=self.simulator.param_labels,
            truths=truths,
            use_tex=use_tex,
        )

        if filename is not None:
            fig.savefig(filename)

        return fig

class SummaryStatisticInference(SimulationBasedInference):
    # NOTE: This does not work for NetworkSimulator. Use EmbeddingNetworkInference instead.
    def __init__(
            self,
            simulator,
            prior,
            density_estimator="kde",
            density_estimator_kwargs={},
            nsample=1000,
            ngridpoint=50,
            grid_range=(1e-2, 1),
            grid_spacing="log",
        ):
        """
        Inference using summary statistics (histograms or KDEs) of the continuous up and down times.

        Parameters
        ----------
        simulator : Simulator
            The simulator to use for generating data.
        prior : torch.distributions.Distribution
            The prior distribution over the parameters.
        density_estimator : str, optional
            The density estimator to use for the summary statistics. Options are "histogram" or "kde". Default is "kde".
        density_estimator_kwargs : dict, optional
            The keyword arguments to pass to the density estimator. Default is {}.
        nsample : int, optional
            The number of samples to draw from the simulator for each parameter set. Default is 1000.
        ngridpoint : int, optional
            The number of grid points to use for the summary statistics. Default is 50.
        grid_range : tuple, optional
            The range of the grid for the summary statistics. Default is (1e-2, 1).
        grid_spacing : str, optional
            The spacing of the grid for the summary statistics. Options are "linear" or "log". Default is "log".
        """
        self.simulator = simulator
        self.simulator.truncate_output = True # To avoid artifact in the summary statistics due to truncation
        assert not isinstance(simulator, NetworkSimulator), "SummaryStatisticInference does not work for NetworkSimulator. Use EmbeddingNetworkInference instead."
        self.prior = prior

        assert density_estimator in ["histogram", "kde"], "Invalid density estimator."
        self.density_estimator = density_estimator
        self.density_estimator_kwargs = density_estimator_kwargs

        self.nsample = nsample
        assert ngridpoint > 0 and type(ngridpoint) is int, "ngridpoint must be a positive integer."
        self.ngridpoint = ngridpoint

        # Set up the grid for evaluation
        assert grid_spacing in ["linear", "log"], "Invalid grid spacing."

        if grid_spacing == "linear":
            # Figure out the bin edges for histograms first
            self.bin_edges = np.histogram_bin_edges([], bins=self.ngridpoint, range=grid_range)
            # Grid points are the midpoints of the bin edges
            self.grid = (self.bin_edges[1:] + self.bin_edges[:-1])/2
        else:
            self.grid = np.geomspace(*grid_range, num=self.ngridpoint, endpoint=False)
            # Figure out the corresponding "bin edges" for histograms
            self.bin_edges = np.r_[
                grid_range[0],
                0.5*(self.grid[:-1] + self.grid[1:]),
                grid_range[1]
            ]

        self.trained_posterior = None

    def train(
            self,
            method="SNPE",
            nsimulation=5000,
            ncore=1,
        ):
        """
        Train the posterior using the simulator.

        Parameters
        ----------
        method : str, optional
            The inference method to use. Default is "SNPE".
        nsimulation : int, optional
            The number of simulations to use for training the posterior.
        ncore : int, optional
            The number of cores to use for training the posterior.
        """

        def simulator_for_sbi(simulation_params):
            if self.density_estimator == "kde":
                return np.concatenate([kde(self.grid) for kde in make_kdes_from_simulation(self.simulator, simulation_params, self.nsample, **self.density_estimator_kwargs)])
            else:
                return np.concatenate(make_histograms_from_simulation(self.simulator, simulation_params, self.nsample, self.bin_edges))

        self.trained_posterior = sbi_infer(
            simulator_for_sbi,
            self.prior,
            method=method,
            num_simulations=nsimulation,
            num_workers=ncore,
        )

    def infer(
            self,
            observations,
            nposterior=10000,
        ):
        """
        Make inferences on the parameters of the duty cycle model.

        Parameters
        ----------
        observations : tuple of array_like
            The observed data, as a tuple of (cont_up_times, cont_down_times).
        nposterior : int, optional
            The number of posterior samples to draw.
        
        Returns
        -------
        posterior_samples : array_like
            The posterior samples.
        log_probs : array_like
            The log probabilities of the posterior samples.
        """
        if self.trained_posterior is None:
            raise ValueError("The posterior has not been trained yet.")
        
        assert nposterior > 0 and type(nposterior) is int, "nposterior must be a positive integer."

        cont_up_times, cont_down_times = observations

        if self.density_estimator == "kde":
            obs = np.concatenate([kde(self.grid) for kde in make_kdes_from_data(cont_up_times, cont_down_times, **self.density_estimator_kwargs)])
        else:
            obs = np.concatenate(make_histograms_from_data(cont_up_times, cont_down_times, self.bin_edges))

        # NOTE Our prior is bounded
        posterior_samples = self.trained_posterior.sample((nposterior,), x=obs)
        log_probs = self.trained_posterior.log_prob(posterior_samples, x=obs)

        return posterior_samples, log_probs

class EmbeddingNetworkInference(SimulationBasedInference):
    """
    Inference for network simulators using a permutation-invariant embedding network.

    Each contiguous up/down segment from any component is treated as one element in a
    variable-length, order-invariant set. The embedding network learns a fixed-size
    representation of this set, which is then used by a neural posterior estimator.

    Parameters
    ----------
    simulator : NetworkSimulator
        The network simulator to use for generating data.
    prior : torch.distributions.Distribution
        The prior distribution over the parameters.
    nrealizations : int, optional
        Number of independent simulations per parameter set during training.
        All realizations are pooled into one observation set per theta. Default is 1.
    max_num_segments : int, optional
        Maximum number of segments per observation set. Excess segments are randomly
        subsampled. Default is 500.
    trial_net_output_dim : int, optional
        Output dimension of the per-segment trial network. Default is 20.
    trial_net_num_hiddens : int, optional
        Hidden layer width of the trial network. Default is 64.
    trial_net_num_layers : int, optional
        Number of layers in the trial network. Default is 3.
    embedding_output_dim : int, optional
        Output dimension of the full permutation-invariant embedding. Default is 20.
    embedding_num_hiddens : int, optional
        Hidden layer width of the post-aggregation FC network. Default is 100.
    embedding_num_layers : int, optional
        Number of layers in the post-aggregation FC network. Default is 2.
    aggregation_fn : str, optional
        Aggregation function for the embedding. "mean" is recommended for robustness
        to varying numbers of realizations at inference time. Default is "mean".
    """
    def __init__(
            self,
            simulator,
            prior,
            nrealizations=1,
            max_num_segments=500,
            trial_net_output_dim=20,
            trial_net_num_hiddens=64,
            trial_net_num_layers=3,
            embedding_output_dim=20,
            embedding_num_hiddens=100,
            embedding_num_layers=2,
            aggregation_fn="mean",
    ):
        assert isinstance(simulator, NetworkSimulator), (
            "EmbeddingNetworkInference requires a NetworkSimulator. "
            "Use SummaryStatisticInference for single-component simulators."
        )
        self.simulator = simulator
        self.prior = prior

        assert nrealizations >= 1, "nrealizations must be >= 1."
        self.nrealizations = nrealizations

        assert max_num_segments >= 10, "max_num_segments must be >= 10."
        self.max_num_segments = max_num_segments

        self.component_names = list(simulator.components.keys())
        self.feature_dim = len(self.component_names) + 3  # start_time, duration, type, one-hot

        # Embedding architecture hyperparameters
        self.trial_net_output_dim = trial_net_output_dim
        self.trial_net_num_hiddens = trial_net_num_hiddens
        self.trial_net_num_layers = trial_net_num_layers
        self.embedding_output_dim = embedding_output_dim
        self.embedding_num_hiddens = embedding_num_hiddens
        self.embedding_num_layers = embedding_num_layers
        self.aggregation_fn = aggregation_fn

        self.trained_posterior = None
        self._actual_max_segments = None

    def _simulate_one(self, theta):
        """Simulate the network once and extract segment features."""
        output = self.simulator.simulate_duty_cycle(theta)
        return extract_segment_features(output, self.component_names, self.simulator.dt)

    @staticmethod
    def _simulate_worker(args):
        """Worker function for multiprocessing. Each worker gets its own simulator copy."""
        theta, nrealizations, simulator, component_names, max_num_segments, seed = args
        # A forked worker inherits the parent's generator state, so reseed per task
        simulator.set_rng(seed)
        dt = simulator.dt
        realization_features = []
        for _ in range(nrealizations):
            output = simulator.simulate_duty_cycle(theta)
            realization_features.append(
                extract_segment_features(output, component_names, dt)
            )
        pooled = np.concatenate(realization_features, axis=0)
        if len(pooled) > max_num_segments:
            idx = simulator.rng.choice(len(pooled), max_num_segments, replace=False)
            pooled = pooled[idx]
        return pooled

    def _simulate(self, nsimulation, ncore=1):
        """
        Simulate training data.

        For each of nsimulation theta values sampled from the prior, runs nrealizations
        independent simulations and pools all segment features into one observation set.

        Parameters
        ----------
        nsimulation : int
            Number of unique parameter sets to sample.
        ncore : int, optional
            Number of CPU cores for parallel simulation. Default is 1.

        Returns
        -------
        theta_tensor : torch.Tensor
            Shape (nsimulation, n_params).
        x_tensor : torch.Tensor
            Shape (nsimulation, actual_max_segments, feature_dim), NaN-padded.
        """
        thetas = self.prior.sample((nsimulation,))

        if ncore > 1:
            # One independent child seed per task, derived from the simulator's generator
            seeds = np.random.SeedSequence(
                int(self.simulator.rng.integers(2**63))
            ).spawn(nsimulation)
            worker_args = [
                (thetas[i], self.nrealizations, self.simulator,
                 self.component_names, self.max_num_segments, seeds[i])
                for i in range(nsimulation)
            ]
            with mp.Pool(ncore) as pool:
                features_list = list(tqdm.tqdm(
                    pool.imap(self._simulate_worker, worker_args),
                    total=nsimulation,
                    desc="Simulating data",
                ))
        else:
            features_list = []
            for i in tqdm.trange(nsimulation, desc="Simulating data"):
                theta_i = thetas[i]
                realization_features = []
                for _ in range(self.nrealizations):
                    realization_features.append(self._simulate_one(theta_i))
                pooled = np.concatenate(realization_features, axis=0)
                if len(pooled) > self.max_num_segments:
                    idx = self.simulator.rng.choice(len(pooled), self.max_num_segments, replace=False)
                    pooled = pooled[idx]
                features_list.append(pooled)

        # Determine actual max and pad
        actual_max = max(len(f) for f in features_list)
        actual_max = min(actual_max, self.max_num_segments)
        self._actual_max_segments = actual_max

        x_tensor = pad_features_to_tensor(features_list, actual_max)
        return thetas, x_tensor

    def train(
            self,
            method="SNPE",
            nsimulation=5000,
            nrealizations=None,
            ncore=1,
            device="cpu",
            data_device="cpu",
            density_estimator_model="maf",
            training_batch_size=200,
            max_num_epochs=2**31 - 1,
            stop_after_epochs=20,
            show_progress_bars=True,
    ):
        """
        Train the posterior using the network simulator.

        Parameters
        ----------
        method : str, optional
            The inference method. Currently only "SNPE" is supported. Default is "SNPE".
        nsimulation : int, optional
            Number of unique parameter sets to simulate. Default is 5000.
        nrealizations : int or None, optional
            Override for nrealizations set at init. If None, uses the init value.
        ncore : int, optional
            Number of CPU cores for parallel simulation. Default is 1.
        device : str, optional
            Device for training (e.g., "cpu", "cuda"). Default is "cpu".
        data_device : str, optional
            Device for storing training data. Use "cpu" to keep data on CPU and only
            move batches to GPU during training (memory efficient). Default is "cpu".
        density_estimator_model : str, optional
            The normalizing flow model type. Options include "maf", "nsf", "mdn".
            Default is "maf".
        training_batch_size : int, optional
            Batch size for training. Default is 200.
        max_num_epochs : int, optional
            Maximum number of training epochs. Default is 2^31 - 1 (early stopping).
        stop_after_epochs : int, optional
            Stop training if validation loss doesn't improve for this many epochs.
            Default is 20.
        show_progress_bars : bool, optional
            Whether to show progress bars during training. Default is True.
        """
        if nrealizations is not None:
            self.nrealizations = nrealizations

        # Simulate all training data
        theta, x = self._simulate(nsimulation, ncore=ncore)

        # Build embedding network
        trial_net = FCEmbedding(
            input_dim=self.feature_dim,
            output_dim=self.trial_net_output_dim,
            num_hiddens=self.trial_net_num_hiddens,
            num_layers=self.trial_net_num_layers,
        )
        embedding_net = PermutationInvariantEmbedding(
            trial_net=trial_net,
            trial_net_output_dim=self.trial_net_output_dim,
            aggregation_fn=self.aggregation_fn,
            num_hiddens=self.embedding_num_hiddens,
            num_layers=self.embedding_num_layers,
            output_dim=self.embedding_output_dim,
        )

        # Build density estimator with the embedding
        density_estimator = posterior_nn(
            model=density_estimator_model,
            embedding_net=embedding_net,
            z_score_x="none",  # Must be "none" due to NaN padding
            z_score_theta="independent",
        )

        # Move prior to training device if needed
        prior = self.prior.to(device) if device != "cpu" else self.prior

        # Train using NPE
        inference = NPE(
            prior=prior,
            density_estimator=density_estimator,
            device=device,
            show_progress_bars=show_progress_bars,
        )
        density_estimator = inference.append_simulations(
            theta, x,
            exclude_invalid_x=False,  # NaN padding is intentional
            data_device=data_device,
        ).train(
            training_batch_size=training_batch_size,
            max_num_epochs=max_num_epochs,
            stop_after_epochs=stop_after_epochs,
        )

        self.trained_posterior = inference.build_posterior(density_estimator)

    def infer(
            self,
            observations,
            device="cpu",
            nposterior=10000,
            batch_size=512,
    ):
        """
        Infer parameters from observed network data.

        Parameters
        ----------
        observations : dict or list of dict
            Observed data. Can be:
            - A single dict {component_name: state_array} (state time series format)
            - A single dict {component_name: (cont_up_times, cont_down_times)} (segment tuple format)
            - A list of such dicts (multiple realizations, all pooled together)
        device : str, optional
            Device for inference. Default is "cpu".
        nposterior : int, optional
            Number of posterior samples to draw. Default is 10000.
        batch_size : int or None, optional
            Batch size for posterior sampling. If None, samples all at once.
            Default is 512.

        Returns
        -------
        posterior_samples : torch.Tensor
            The posterior samples, shape (nposterior, n_params).
        log_probs : torch.Tensor
            The log probabilities of the posterior samples.
        """
        if self.trained_posterior is None:
            raise ValueError("The posterior has not been trained yet.")

        assert nposterior > 0 and type(nposterior) is int, "nposterior must be a positive integer."

        # Normalize observations to a list of dicts
        if isinstance(observations, dict):
            observations_list = [observations]
        elif isinstance(observations, list):
            observations_list = observations
        else:
            raise TypeError("observations must be a dict or a list of dicts.")

        # Extract and pool features from all realizations
        all_features = []
        for obs in observations_list:
            all_features.append(
                extract_segment_features(obs, self.component_names, self.simulator.dt)
            )
        pooled = np.concatenate(all_features, axis=0)

        # Subsample if exceeding the training-time max
        if len(pooled) > self._actual_max_segments:
            idx = self.simulator.rng.choice(len(pooled), self._actual_max_segments, replace=False)
            pooled = pooled[idx]

        # Pad to expected shape: (1, _actual_max_segments, feature_dim)
        x_obs = np.full((1, self._actual_max_segments, self.feature_dim), np.nan)
        x_obs[0, :len(pooled), :] = pooled
        x_obs = torch.tensor(x_obs, dtype=torch.float32)

        # Sample from posterior, optionally in batches
        if batch_size is not None and nposterior > batch_size:
            all_samples = []
            all_log_probs = []
            remaining = nposterior
            while remaining > 0:
                n = min(batch_size, remaining)
                samples = self.trained_posterior.sample((n,), x=x_obs)
                log_probs = self.trained_posterior.log_prob(samples, x=x_obs)
                all_samples.append(samples)
                all_log_probs.append(log_probs)
                remaining -= n
            posterior_samples = torch.cat(all_samples, dim=0)
            log_probs = torch.cat(all_log_probs, dim=0)
        else:
            posterior_samples = self.trained_posterior.sample((nposterior,), x=x_obs)
            log_probs = self.trained_posterior.log_prob(posterior_samples, x=x_obs)

        return posterior_samples, log_probs
