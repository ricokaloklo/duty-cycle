"""
duty-cycle: realistic duty cycles of a gravitational-wave detector network.

The states of a detector in the time series of the package are _UP (1, observing) and _DOWN
(0, not observing); _UNDEF (-1) marks steps not yet simulated. See duty_cycle.generate for the
full generative model.
"""
_UP = 1 # Detector is in observation-intent/science mode
_DOWN = 0 # Detector is NOT in observation-intent/science mode

# NOTE This state is not strictly necessary, but can be useful for initialization
_UNDEF = -1 # Detector state is undefined

from . import simulate
from . import simulate_external
from . import simulate_network
from . import utils
from . import visualize
