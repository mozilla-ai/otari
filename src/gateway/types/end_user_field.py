"""The field a provider call is configured to carry the end-user identifier in.

The value lives here rather than beside the code that reads it because two
layers name it: ``core/config.py`` types the setting with it, and the inference
services resolve it per call. Both may import a type, and neither may import the
other.
"""

from enum import StrEnum


class EndUserField(StrEnum):
    """The end-user field a model's deployment is known to accept.

    ``DEFAULT`` applies no override: the provider's own field, and nothing where a
    provider serves another lab's model. ``NONE`` withholds the identifier.
    """

    DEFAULT = "default"
    NONE = "none"
    SAFETY_IDENTIFIER = "safety_identifier"
    USER = "user"
