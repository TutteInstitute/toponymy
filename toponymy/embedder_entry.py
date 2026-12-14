"""An embedder held in the store, with what is needed to recognise it later.

An ``EmbedderEntry`` is a corpus entry whose value is a model, anything with
``encode``. It keeps the signature of that model (see ``embedder_signature``), a
few facts about it that are safe to save, and a description from the user. The
model itself is never saved: after a load the entry is empty but still carries the
signature, and binding a model checks it against that signature.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, Optional

from toponymy.annotation import CorpusEntry, EntryState
from toponymy.embedder_signature import (
    DEFAULT_THRESHOLD,
    EmbedderMismatchError,
    EmbedderSignature,
    SignatureComparison,
    check_embedder,
    compute_signature,
)

# Only these attributes are read from a model, so nothing like an API key can end up
# in the metadata.
_NAME_ATTRIBUTES = ("model_name", "model_name_or_path", "model_id", "model", "name")
_URL_ATTRIBUTES = ("base_url", "host", "api_base")
_MAX_LENGTH = 200
_CREDENTIALS = re.compile(r"^((?:[A-Za-z][A-Za-z0-9+.-]*:)?//)?[^/@\s]*@")


def _attribute(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _text(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()[:_MAX_LENGTH]
    return None


def _without_credentials(url: str) -> str:
    """Drop any user information, query and fragment from a URL or host."""
    url = re.split(r"[?#]", url, maxsplit=1)[0]
    return _CREDENTIALS.sub(lambda match: match.group(1) or "", url)


def extract_embedder_metadata(model: Any) -> Dict[str, str]:
    """Facts about a model that help a person recognise it later.

    Only the class, a model name and a URL or host are looked for, and only on a
    short list of attributes. User information, the query and the fragment are
    removed from the URL. Nothing here identifies the model for checking, which is
    the job of its signature.

    Parameters
    ----------
    model : Any
        An embedder.

    Returns
    -------
    dict of str to str
        ``class``, and ``model_name`` and ``url`` when the model has them.
    """
    metadata = {"class": f"{type(model).__module__}.{type(model).__qualname__}"}
    name = next(
        (n for n in map(_text, (_attribute(model, a) for a in _NAME_ATTRIBUTES)) if n),
        None,
    )
    if name is None:
        # sentence-transformers keeps the name of the model it was made from here
        name = _text(_attribute(_attribute(model, "model_card_data"), "base_model"))
    if name is not None:
        metadata["model_name"] = name
    url = next(
        (u for u in map(_text, (_attribute(model, a) for a in _URL_ATTRIBUTES)) if u),
        None,
    )
    if url is not None:
        metadata["url"] = _without_credentials(url)
    return metadata


class EmbedderEntry(CorpusEntry):
    """A named embedder, with its signature, metadata and a description.

    The value is the model itself, so an annotator that reads this entry gets
    something it can call ``encode`` on, and the entry passes ``encode`` through
    for callers that hold the entry instead.

    A new entry made with a model records that model's signature. An entry made
    without one, which is what loading gives, is empty and keeps the signature it
    was saved with. ``bind`` checks a model against that signature before it
    becomes the value, and so does ``write``.

    Parameters
    ----------
    name : str
        The entry's name in the store.
    model : Any, optional
        An embedder. If None the entry starts empty.
    description : str, optional
        Anything the user wants to remember about the model.
    signature : EmbedderSignature, optional
        The saved signature of an entry that is being restored.
    metadata : dict of str to str, optional
        The saved metadata of an entry that is being restored. If a model is given
        and this is not, it is taken from the model.
    """

    # TODO: change this to kind = "model" once the executor changes of #273 are in. The
    # kind is meant to cover embedders and LLM namers alike, with this class and an
    # LLM entry sharing a base. It is "corpus" for now so that inputs that read corpus
    # entries read this one without changes to the executor, which is being rewritten.
    # The kind will need an input spec that reads it and entries in the executor's
    # kind tables, and a serializer can then dispatch on the kind in place of
    # isinstance.
    def __init__(
        self,
        name: str,
        model: Any = None,
        *,
        description: Optional[str] = None,
        signature: Optional[EmbedderSignature] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(name)
        self.description = description
        self._signature = signature
        self.metadata: Dict[str, str] = dict(metadata) if metadata is not None else {}
        if model is not None:
            if metadata is None:
                self.metadata = extract_embedder_metadata(model)
            self.bind(model)

    @property
    def signature(self) -> Optional[EmbedderSignature]:
        """The signature the entry checks models against, None until it has one."""
        return self._signature

    def bind(
        self,
        model: Any,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        on_mismatch: str = "raise",
    ) -> Optional[SignatureComparison]:
        """Make ``model`` the value, after checking it against the signature.

        If the entry has no signature yet, the model's becomes the entry's and
        nothing is checked.

        Parameters
        ----------
        model : Any
            An embedder.
        threshold : float, optional
            The smallest cosine counted as the same space, by default 0.9.
        on_mismatch : {"raise", "warn"}, optional
            What to do if the model does not match. "raise" raises
            ``EmbedderMismatchError`` and leaves the entry as it was. "warn" warns
            and binds the model anyway, keeping the saved signature.

        Returns
        -------
        SignatureComparison or None
            The outcome of the check, None if there was no signature to check.
        """
        if on_mismatch not in ("raise", "warn"):
            raise ValueError(
                f"on_mismatch must be 'raise' or 'warn', got {on_mismatch!r}"
            )
        if self._signature is None:
            self._signature = compute_signature(model)
            CorpusEntry.write(self, model)
            return None
        comparison = check_embedder(model, self._signature, threshold)
        if not comparison.compatible:
            message = f"embedder {self.name!r}: {comparison.reason}"
            if on_mismatch == "raise":
                raise EmbedderMismatchError(message)
            warnings.warn(message, stacklevel=2)
        CorpusEntry.write(self, model)
        return comparison

    def write(self, value: Any) -> None:
        """Bind ``value`` as the model, checking it like ``bind`` does."""
        self.bind(value)

    def encode(self, texts, *args, **kwargs):
        """Pass ``encode`` through to the model."""
        if self.state is not EntryState.COMPUTED:
            raise RuntimeError(
                f"embedder {self.name!r} has no model bound (it is {self.state.value}); "
                "bind one with Store.add_embedder or EmbedderEntry.bind"
            )
        return self.value.encode(texts, *args, **kwargs)

    def to_dict(self) -> Dict[str, Any]:
        """The JSON-serialisable parts of the entry. The model is not among them."""
        return {
            "name": self.name,
            "description": self.description,
            "metadata": dict(self.metadata),
            "signature": None if self._signature is None else self._signature.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbedderEntry":
        """An empty entry that remembers what ``to_dict`` saved."""
        signature = data.get("signature")
        return cls(
            data["name"],
            description=data.get("description"),
            signature=(
                None if signature is None else EmbedderSignature.from_dict(signature)
            ),
            metadata=data.get("metadata") or {},
        )

    def __repr__(self) -> str:
        model = self.metadata.get("model_name")
        detail = f", model={model!r}" if model else ""
        return f"EmbedderEntry(name={self.name!r}, state={self.state.value}{detail})"
