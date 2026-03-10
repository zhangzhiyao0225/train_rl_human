import os

NEOBOT_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
NEOBOT_ENVS_DIR = os.path.join(NEOBOT_ROOT_DIR, "neobot", "envs")

from . import utils
