from .alpha.alpha_env import NeobotAlpha
from .alpha.alpha_config import AlphaEnvConfig, AlphaAlgoConfig
from .alpha.alpha_msl_config import AlphaEnvConfig as AlphaMslEnvConfig
from .alpha.alpha_msl_config import AlphaAlgoConfig as AlphaMslAlgoConfig
from .alpha.alpha_msl_efc_config import AlphaEnvConfig as AlphaMslEfcEnvConfig
from .alpha.alpha_msl_efc_config import AlphaAlgoConfig as AlphaMslEfcAlgoConfig

from .beta.beta_env import NeobotBeta
from .beta.beta_config import BetaEnvConfig, BetaAlgoConfig
from .beta.beta_msl_config import BetaEnvConfig as BetaMslEnvConfig
from .beta.beta_msl_config import BetaAlgoConfig as BetaMslAlgoConfig
from .beta.beta_msl_efc_config import BetaEnvConfig as BetaMslEfcEnvConfig
from .beta.beta_msl_efc_config import BetaAlgoConfig as BetaMslEfcAlgoConfig

from .beta_13dof.beta_13dof_env import NeobotBeta as NeobotBeta13Dof
from .beta_13dof.beta_13dof_msl_efc_config import (
    BetaEnvConfig as Beta13DofMslEfcEnvConfig,
)
from .beta_13dof.beta_13dof_msl_efc_config import (
    BetaAlgoConfig as Beta13DofMslEfcAlgoConfig,
)

from .beta_21dof.beta_21dof_env import NeobotBeta as NeobotBeta21Dof
from .beta_21dof.beta_21dof_msl_efc_config import (
    BetaEnvConfig as Beta21DofMslEfcEnvConfig,
)
from .beta_21dof.beta_21dof_msl_efc_config import (
    BetaAlgoConfig as Beta21DofMslEfcAlgoConfig,
)
