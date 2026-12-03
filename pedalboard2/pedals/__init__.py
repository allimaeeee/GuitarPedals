"""All pedals.  Importing this package registers every class for JSON presets."""
from .gain import Gain
from .overdrive import Overdrive
from .fuzz import Fuzz
from .distortion import Distortion
from .amp import Amp
from .delay import Delay
from .chorus import Chorus
from .phaser import Phaser
from .univibe import Univibe
from .reverb import Reverb
from .pitch import PitchShifter, Octaver
from .tuner import Tuner
from .looper import Looper
from ..core import REGISTRY  # noqa: F401
from ..board import Parallel  # noqa: F401
