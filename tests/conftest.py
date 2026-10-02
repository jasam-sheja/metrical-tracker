import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)  # the tracker code uses CWD-relative data paths


@pytest.fixture(scope="session")
def config():
    from configs.config import get_cfg_defaults
    cfg = get_cfg_defaults()
    cfg.actor = os.path.join(ROOT, 'input/wojtek')
    cfg.config_name = 'test'
    return cfg


@pytest.fixture(scope="session")
def flame(config):
    from flame.FLAME import FLAME
    return FLAME(config).to('cuda')


@pytest.fixture(scope="session")
def renderer(config):
    from renderer import Renderer
    return Renderer(tuple(config.image_size), obj_filename='data/head_template_mesh.obj').to('cuda')
