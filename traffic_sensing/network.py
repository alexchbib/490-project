"""Shared verified HTTPS configuration for Python installations missing a CA bundle."""
from functools import lru_cache
import ssl
import certifi


@lru_cache(maxsize=1)
def verified_context():
    # Retain default/custom trust roots and supplement with Mozilla's CA bundle.
    # Certificate-chain and hostname verification stay enabled.
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context
