import pytest

from deblur36.config import load_config
from deblur36.fonts import verify_fonts


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    verify_fonts(c)   # tests need the pinned fonts: python -m deblur36 fetch-fonts
    return c
