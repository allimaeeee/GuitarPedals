"""All pedals.  Importing this package registers every class for JSON presets."""
from .gain import Gain
from .gate import NoiseGate
from .compressor import Compressor
from .overdrive import Overdrive
from .fuzz import Fuzz
from .distortion import Distortion
from ..core import REGISTRY  # noqa: F401
from .eq import EQ
from .filter import Filter
from .wah import Wah
from .delay import Delay
from .chorus import Chorus
from .reverb import Reverb
from .cab import Cab
from .amp import Amp
from ..board import Parallel  # noqa: F401
from .phaser import Phaser
from .tremolo import Tremolo
from .univibe import Univibe
from .pitch import PitchShifter, Octaver
from .tuner import Tuner
from .looper import Looper
from .buffer import Buffer
from .di import DIBox
