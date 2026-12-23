"""The check that keeps a credential out of a saved recipe.

A recipe is saved with a store, so a setting that looks like a credential, by its name or
by its value, is refused when the recipe is made. The check is a heuristic and the
backstop: the safest design is for each kind to accept only the settings it names.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

_SECRET_SEGMENTS = frozenset(
    {
        "key",
        "keys",
        "apikey",
        "token",
        "secret",
        "secrets",
        "password",
        "passwd",
        "pwd",
        "passphrase",
        "credential",
        "credentials",
        "authorization",
        "auth",
        "oauth",
        "bearer",
        "jwt",
        "cookie",
        "cookies",
        "signature",
        "sig",
        "dsn",
    }
)
# Names glued together without a separator, such as ``accesskey`` or ``ACCESSKEY``
_SECRET_COMPOUNDS = (
    "apikey",
    "apitoken",
    "accesskey",
    "secretkey",
    "privatekey",
    "accesstoken",
    "authtoken",
    "connectionstring",
)
# Query parameters that carry a secret in a URL (SAS tokens, function keys)
_SECRET_QUERY_NAMES = frozenset({"code", "sas"})
# Values that are credentials whatever they are called
_SECRET_VALUE = re.compile(
    r"^(?:Bearer\s+\S{8,}"
    r"|Basic\s+[A-Za-z0-9+/=]{8,}"
    r"|sk-[A-Za-z0-9_-]{16,}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,})$"
)
_USER_INFORMATION = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:)?//[^/@\s]*@")
_QUERY_NAME = re.compile(r"[?&;]([^=&;#\s]+)=")


def looks_like_secret_name(name: str) -> bool:
    """Whether a setting's name looks like a credential."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()
    segments = re.split(r"[^a-z0-9]+", spaced)
    if any(segment in _SECRET_SEGMENTS for segment in segments):
        return True
    squashed = "".join(segments)
    return any(compound in squashed for compound in _SECRET_COMPOUNDS)


def check_for_secrets(
    value: Any, path: str, error: type[Exception] = ValueError
) -> None:
    """Raise ``error`` if a name or value in ``value`` looks like a credential.

    Parameters
    ----------
    value : Any
        Plain JSON: mappings, lists, strings and numbers.
    path : str
        Where ``value`` is, for the message.
    error : type of Exception, optional
        What to raise.
    """
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise error(
                    f"recipe param names must be strings, got {key!r} in {path}"
                )
            if looks_like_secret_name(key):
                raise error(
                    f"{path}.{key} looks like a credential, and a recipe is saved. "
                    "Leave it out and give the key through an environment variable "
                    "or a dotenv file"
                )
            check_for_secrets(item, f"{path}.{key}", error)
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            check_for_secrets(item, f"{path}[{i}]", error)
    elif isinstance(value, str):
        if _SECRET_VALUE.match(value.strip()):
            raise error(
                f"{path} looks like a credential, and a recipe is saved. "
                "Leave it out and give it through an environment variable "
                "or a dotenv file"
            )
        if _USER_INFORMATION.match(value):
            raise error(
                f"{path} is a URL with credentials in it, and a recipe is saved. "
                "Leave them out of the URL"
            )
        for name in _QUERY_NAME.findall(value):
            if looks_like_secret_name(name) or name.lower() in _SECRET_QUERY_NAMES:
                raise error(
                    f"{path} has a {name!r} query parameter that looks like a "
                    "credential, and a recipe is saved. Leave it out of the URL"
                )
