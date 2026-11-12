"""CodeLocator: rank source files by how likely they are to need a bug fix."""

__version__ = "0.1.0"

from .locator import Locator  # noqa: E402  (needs __version__ above)

__all__ = ["Locator", "__version__"]
