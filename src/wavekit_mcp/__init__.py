from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("wavekit-mcp")
except PackageNotFoundError:
    __version__ = "unknown"

from .config import Config
from .server import create_server, main
from .session import SessionManager

__all__ = ["Config", "SessionManager", "create_server", "main", "__version__"]
