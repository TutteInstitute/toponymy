import os
import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, wait_fixed


from typing import Optional, List, Protocol, Sequence
from toponymy._utils import handle_verbose_params, resolve_api_key


class TextEmbedderProtocol(Protocol):
    """Protocol defining the minimal interface required by a text embedder."""

    def encode(
        self,
        texts: Sequence[str],
        show_progress_bar: Optional[bool],
        *args,
        **kwargs,
    ) -> NDArray[np.floating]: ...


# LiteLLM (any provider LiteLLM supports for embeddings)
try:
    import litellm

    class LiteLLMEmbedder:
        """
        Embed texts with any embedding model that LiteLLM supports, through one
        interface. For the list of providers, see
        https://docs.litellm.ai/docs/embedding/supported_embedding.

        Parameters
        ----------
        model: str
            The LiteLLM model string in ``provider/model`` form, for example
            ``"cohere/embed-multilingual-v3.0"`` or ``"openai/text-embedding-3-small"``.

        api_key: str, optional
            The API key for the provider. If not given, the ``<PROVIDER>_API_KEY``
            environment variable is used (for example ``COHERE_API_KEY``). If that is
            not set either, LiteLLM looks up the provider's key itself.

        api_base: str, optional
            Optional LiteLLM/OpenAI-compatible API base, for proxies or local servers.

        batch_size: int, optional
            Number of texts sent in one request. Default is 96.

        input_type: str, optional
            Provider-specific input type, such as ``"search_query"`` for Cohere.
            Not sent when None (the default). Providers that don't use it ignore it
            or reject it, depending on LiteLLM's handling for that provider.

        dimensions: int, optional
            Requested output dimension, for models that support it (for example
            OpenAI ``text-embedding-3-*``). Not sent when None (the default).

        timeout: float, optional
            Request timeout in seconds. Not sent when None, so LiteLLM's default
            applies.

        provider_kwargs: dict[str, Any], optional
            Additional keyword arguments passed directly to ``litellm.embedding()``.
            They are merged into the call but can't override ``model`` or ``input``.

        Attributes
        ----------
        model: str
            The LiteLLM model string being used.

        base_url: str or None
            The API base in use (the ``api_base`` argument).
        """

        def __init__(
            self,
            model: str,
            api_key: Optional[str] = None,
            api_base: Optional[str] = None,
            batch_size: int = 96,
            input_type: Optional[str] = None,
            dimensions: Optional[int] = None,
            timeout: Optional[float] = None,
            provider_kwargs: Optional[dict] = None,
        ):
            self.model = model
            self.api_base = api_base
            self.base_url = api_base
            self.batch_size = batch_size
            self.input_type = input_type
            self.dimensions = dimensions
            self.timeout = timeout
            self.provider_kwargs = dict(provider_kwargs) if provider_kwargs else {}
            provider = model.split("/", 1)[0] if "/" in model else None
            self._api_key = resolve_api_key(
                api_key,
                env_new=f"{provider.upper()}_API_KEY" if provider else None,
                required=False,
            )

        def _embedding_kwargs(self, texts: List[str]) -> dict:
            kwargs = dict(self.provider_kwargs)
            kwargs["model"] = self.model
            kwargs["input"] = texts
            if self._api_key is not None:
                kwargs["api_key"] = self._api_key
            if self.api_base is not None:
                kwargs["api_base"] = self.api_base
            if self.input_type is not None:
                kwargs["input_type"] = self.input_type
            if self.dimensions is not None:
                kwargs["dimensions"] = self.dimensions
            if self.timeout is not None:
                kwargs["timeout"] = self.timeout
            return kwargs

        @staticmethod
        def _field(item, name):
            # LiteLLM returns items as dicts or objects, depending on the provider.
            if isinstance(item, dict):
                return item.get(name)
            return getattr(item, name, None)

        def _encode_batch(self, texts: List[str]) -> np.ndarray:
            response = litellm.embedding(**self._embedding_kwargs(texts))
            items = list(response.data)
            if len(items) != len(texts):
                raise ValueError(
                    f"Expected {len(texts)} embeddings from {self.model}, "
                    f"but got {len(items)}."
                )
            indices = [self._field(item, "index") for item in items]
            if any(index is None for index in indices):
                if len(texts) == 1:
                    return np.asarray([self._field(items[0], "embedding")], dtype=float)
                # Without an index we can't trust the order, so embed one at a time.
                return np.vstack([self._encode_batch([text]) for text in texts])
            ordered = sorted(zip(indices, items), key=lambda pair: pair[0])
            return np.asarray(
                [self._field(item, "embedding") for _, item in ordered], dtype=float
            )

        def encode(
            self,
            texts: List[str],
            verbose: bool = None,
            show_progress_bar: bool = None,
        ) -> np.ndarray:
            show_progress_bar_val, _ = handle_verbose_params(
                verbose=verbose,
                show_progress_bar=show_progress_bar,
                default_verbose=False,
            )
            texts = list(texts)
            if len(texts) == 0:
                return np.empty((0, 0), dtype=float)

            result = []
            for i in tqdm(
                range(0, len(texts), self.batch_size),
                desc="embedding texts",
                disable=(not show_progress_bar_val),
            ):
                result.append(self._encode_batch(texts[i : i + self.batch_size]))

            return np.vstack(result)

except ImportError:
    pass


# Cohere
try:
    import cohere

    class CohereEmbedder:
        def __init__(
            self,
            api_key: str = None,
            model: str = "embed-multilingual-v3.0",
            base_url: str = None,
            httpx_client: Optional[httpx.Client] = None,
        ):
            api_key = resolve_api_key(
                api_key, env_new="COHERE_API_KEY", env_legacy="CO_API_KEY"
            )
            self.co = cohere.ClientV2(api_key=api_key)
            self.model = model
            self.base_url = base_url
            self.httpx_client = httpx_client
            self.input_type = "search_query"  # We will be embedding keyphrases and subtopic names to match against documents
            self.embedding_types = ["float"]

        def encode(
            self, texts: List[str], verbose: bool = None, show_progress_bar: bool = None
        ) -> np.ndarray:
            # Handle verbose parameters
            show_progress_bar_val, _ = handle_verbose_params(
                verbose=verbose,
                show_progress_bar=show_progress_bar,
                default_verbose=False,
            )

            result = []
            for i in tqdm(
                range(0, len(texts), 96),
                desc="embedding texts",
                disable=(not show_progress_bar_val),
            ):
                response = self.co.embed(
                    texts=texts[i : i + 96],
                    model=self.model,
                    input_type=self.input_type,
                    embedding_types=self.embedding_types,
                )
                result.append(np.asarray(response.embeddings.float_))

            return np.vstack(result)

except ImportError:
    pass

# OpenAI
try:
    import openai

    class OpenAIEmbedder:

        def __init__(
            self,
            api_key: str = None,
            model: str = "text-embedding-3-small",
            base_url: str = None,
            http_client: Optional[httpx.Client] = None,
        ):
            api_key = resolve_api_key(api_key, env_new="OPENAI_API_KEY")
            self.api_key = api_key
            self.model = model
            self.base_url = base_url
            self.http_client = http_client

            self.client = openai.OpenAI(
                api_key=api_key, base_url=base_url, http_client=http_client
            )

        def encode(
            self, texts: List[str], verbose: bool = None, show_progress_bar: bool = None
        ) -> np.ndarray:
            # Handle verbose parameters
            show_progress_bar_val, _ = handle_verbose_params(
                verbose=verbose,
                show_progress_bar=show_progress_bar,
                default_verbose=False,
            )

            result = []
            for i in tqdm(
                range(0, len(texts), 96),
                desc="embedding texts",
                disable=(not show_progress_bar_val),
            ):
                response = self.client.embeddings.create(
                    input=texts[i : i + 96], model=self.model, encoding_format="float"
                )
                result.append(np.asarray([item.embedding for item in response.data]))

            return np.vstack(result)

except ImportError:
    pass

# Anthropic
try:
    import anthropic

    class AnthropicEmbedder:
        def __init__(
            self,
            api_key: str = None,
            model: str = "claude-haiku-4-5-20251001",
            base_url: str = None,
            httpx_client: Optional[httpx.Client] = None,
        ):
            api_key = resolve_api_key(api_key, env_new="ANTHROPIC_API_KEY")
            self.client = anthropic.Anthropic(api_key=api_key)
            self.model = model
            self.base_url = base_url
            self.httpx_client = httpx_client

        def encode(
            self, texts: List[str], verbose: bool = None, show_progress_bar: bool = None
        ) -> np.ndarray:
            # Handle verbose parameters
            show_progress_bar_val, _ = handle_verbose_params(
                verbose=verbose,
                show_progress_bar=show_progress_bar,
                default_verbose=False,
            )

            result = []
            for i in tqdm(
                range(0, len(texts), 96),
                desc="embedding texts",
                disable=(not show_progress_bar_val),
            ):
                batch = texts[i : i + 96]
                # Anthropic embeddings are done one at a time in the current API
                batch_embeddings = []
                for text in tqdm(
                    batch,
                    desc="embedding batch",
                    disable=(not show_progress_bar),
                    leave=False,
                ):
                    response = self.client.embeddings.create(
                        model=self.model,
                        input=text,
                    )
                    batch_embeddings.append(response.embedding)
                result.append(np.array(batch_embeddings))

            return np.vstack(result)

except ImportError:
    pass

# Microsoft Azure
try:
    import azure.ai.inference
    from azure.core.credentials import AzureKeyCredential

    class AzureAIEmbedder:
        def __init__(
            self, api_key: str = None, endpoint: str = None, model: str = None
        ):
            api_key = resolve_api_key(api_key, env_new="AZURE_API_KEY")
            if endpoint is None:
                endpoint = os.getenv("AZURE_ENDPOINT")
            if not endpoint:
                raise ValueError(
                    "No Azure endpoint provided. Set AZURE_ENDPOINT environment variable "
                    "or pass endpoint parameter to AzureAIEmbedder."
                )
            self.credentials = AzureKeyCredential(api_key)
            self.client = azure.ai.inference.EmbeddingsClient(
                endpoint=endpoint, credential=self.credentials
            )
            self.model = model
            if self.model is None:
                raise ValueError(
                    "No Azure AI model specified. Pass the model parameter to AzureAIEmbedder "
                    "(e.g., model='text-embedding-3-small')."
                )

        @retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=4, max=10),
        )
        def _encode_batch(self, texts: list) -> np.ndarray:
            # Call the Azure AI Inference API
            response = self.client.embed(
                model=self.model,
                input=[str(x) if len(x) > 0 else "[NO_TEXT]" for x in texts],
            )
            # Extract embeddings from the response
            embeddings = [item.embedding for item in response.data]
            if len(embeddings) != len(texts):
                print(
                    f"Warning: Expected {len(texts)} embeddings, but got {len(embeddings)}."
                )
                print(f"Texts: {texts}")
            assert len(embeddings) == len(texts)
            return np.array(embeddings)

        def encode(
            self, texts: list, verbose: bool = None, show_progress_bar: bool = None
        ) -> np.ndarray:
            # Handle verbose parameters
            show_progress_bar_val, _ = handle_verbose_params(
                verbose=verbose,
                show_progress_bar=show_progress_bar,
                default_verbose=False,
            )

            result = []

            for i in tqdm(
                range(0, len(texts), 96),
                desc="embedding texts",
                disable=(not show_progress_bar_val),
            ):
                embeddings = self._encode_batch(texts[i : i + 96])
                result.append(embeddings)

            return np.vstack(result)

except ImportError as e:
    pass

# Mistral
try:
    import mistralai.client

    class MistralEmbedder:
        def __init__(self, api_key: str = None, model: str = "mistral-embed"):
            api_key = resolve_api_key(api_key, env_new="MISTRAL_API_KEY")
            self.client = mistralai.client.Mistral(api_key=api_key)
            self.model = model

        def encode(
            self, texts: List[str], verbose: bool = None, show_progress_bar: bool = None
        ) -> np.ndarray:
            # Handle verbose parameters
            show_progress_bar_val, _ = handle_verbose_params(
                verbose=verbose,
                show_progress_bar=show_progress_bar,
                default_verbose=False,
            )

            result = []
            for i in tqdm(
                range(0, len(texts), 96),
                desc="embedding texts",
                disable=(not show_progress_bar_val),
            ):
                response = self.client.embeddings.create(
                    model=self.model, inputs=texts[i : i + 96]
                )
                result.append(np.array([item.embedding for item in response.data]))

            return np.vstack(result)

except ImportError:
    pass

# Voyage AI
try:
    import requests

    class VoyageAIEmbedder:
        def __init__(self, api_key: str = None, model: str = "voyage-2"):
            api_key = resolve_api_key(api_key, env_new="VOYAGEAI_API_KEY")
            self.api_key = api_key
            self.model = model
            self.base_url = "https://api.voyageai.com/v1/embeddings"
            self.headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }

        def encode(
            self, texts: List[str], verbose: bool = None, show_progress_bar: bool = None
        ) -> np.ndarray:
            # Handle verbose parameters
            show_progress_bar_val, _ = handle_verbose_params(
                verbose=verbose,
                show_progress_bar=show_progress_bar,
                default_verbose=False,
            )

            result = []
            for i in tqdm(
                range(0, len(texts), 96),
                desc="embedding texts",
                disable=(not show_progress_bar_val),
            ):
                response = requests.post(
                    self.base_url,
                    headers=self.headers,
                    json={
                        "model": self.model,
                        "input": texts[i : i + 96],
                        "encoding_format": "float",
                    },
                )
                response.raise_for_status()
                data = response.json()
                result.append(np.array([item["embedding"] for item in data["data"]]))

            return np.vstack(result)

except ImportError:
    pass

try:
    import vllm

    class VLLMEmbedder:
        def __init__(self, model: str = "all-MiniLM-L6-v2", kwargs: dict = None):
            self.llm = vllm.LLM(model=model, task="embed", **(kwargs or {}))

        def encode(
            self, texts: List[str], verbose: bool = None, show_progress_bar: bool = None
        ) -> np.ndarray:
            # Handle verbose parameters
            show_progress_bar_val, _ = handle_verbose_params(
                verbose=verbose,
                show_progress_bar=show_progress_bar,
                default_verbose=False,
            )

            outputs = self.llm.embed(texts, use_tqdm=show_progress_bar_val)
            embeddings = np.vstack([o.outputs.embedding for o in outputs])
            return embeddings

except ImportError:
    pass
