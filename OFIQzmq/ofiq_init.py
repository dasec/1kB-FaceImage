"""
OFIQ Python adapter initialization helper
that loads the OFIQ installation path from the
fiqat config file.
"""

# - # Standard imports:
from typing import Optional
from pathlib import Path

# - # External imports:
# None

# - # Toolkit imports:
import fiqat

# - # Local imports:
from .ofiq_zmq import OfiqZmq


def init_ofiq_zmq(ofiq_path: Optional[Path] = None) -> OfiqZmq:
  """See the README.md."""
  if ofiq_path is None:
    config = fiqat.config.load_config_data()
    ofiq_path = Path(config['ofiq_path']['ofiq_path'])
  return OfiqZmq(ofiq_path)
