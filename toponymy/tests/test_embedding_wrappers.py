import pytest
import numpy as np
from unittest.mock import MagicMock, patch
import sys

# Import your module (assuming it's called embedders.py)
# If your module has a different name, adjust this import
sys.path.append(".")
import toponymy.embedding_wrappers as embedders


class TestCohereEmbedder:
    @patch("cohere.ClientV2")
    def test_encode(self, mock_client_v2):
        # Set up mock response
        mock_client = MagicMock()
        mock_client_v2.return_value = mock_client

        mock_response = MagicMock()
        mock_response.embeddings.float_ = [[0.1, 0.2], [0.3, 0.4]]
        mock_client.embed.return_value = mock_response

        # Create the embedder and call encode
        embedder = embedders.CohereEmbedder(api_key="fake_key")
        texts = ["sample text 1", "sample text 2"]
        result = embedder.encode(texts)

        # Verify the result
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)
        np.testing.assert_almost_equal(result, np.array([[0.1, 0.2], [0.3, 0.4]]))

        # Verify API was called correctly
        mock_client.embed.assert_called_once_with(
            texts=texts,
            model="embed-multilingual-v3.0",
            input_type="search_query",
            embedding_types=["float"],
        )

    @patch("cohere.ClientV2")
    def test_legacy_co_api_key(self, mock_client_v2, monkeypatch):
        # Verify that CO_API_KEY works with deprecation warning
        monkeypatch.delenv("COHERE_API_KEY", raising=False)
        monkeypatch.setenv("CO_API_KEY", "dummy")

        with pytest.warns(
            FutureWarning, match="CO_API_KEY.*deprecated.*COHERE_API_KEY"
        ):
            embedder = embedders.CohereEmbedder()

        # Verify the embedder was created (mock client was called)
        mock_client_v2.assert_called_once_with(api_key="dummy")


class TestOpenAIEmbedder:
    @patch("openai.OpenAI")
    def test_encode(self, mock_openai):
        # Set up mock response
        mock_client = MagicMock()
        mock_openai.return_value = mock_client

        mock_data_item1 = MagicMock()
        mock_data_item1.embedding = [0.1, 0.2]
        mock_data_item2 = MagicMock()
        mock_data_item2.embedding = [0.3, 0.4]

        mock_response = MagicMock()
        mock_response.data = [mock_data_item1, mock_data_item2]
        mock_client.embeddings.create.return_value = mock_response

        # Create the embedder and call encode
        embedder = embedders.OpenAIEmbedder(api_key="fake_key")
        texts = ["sample text 1", "sample text 2"]
        result = embedder.encode(texts)

        # Verify the result
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)
        np.testing.assert_almost_equal(result, np.array([[0.1, 0.2], [0.3, 0.4]]))

        # Verify API was called correctly
        mock_client.embeddings.create.assert_called_once()


class TestAnthropicEmbedder:
    @patch("anthropic.Anthropic")
    def test_encode(self, mock_anthropic):
        # Set up mock response
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client

        mock_response1 = MagicMock()
        mock_response1.embedding = [0.1, 0.2]
        mock_response2 = MagicMock()
        mock_response2.embedding = [0.3, 0.4]

        mock_client.embeddings.create.side_effect = [mock_response1, mock_response2]

        # Create the embedder and call encode
        embedder = embedders.AnthropicEmbedder(api_key="fake_key")
        texts = ["sample text 1", "sample text 2"]
        result = embedder.encode(texts)

        # Verify the result
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)
        np.testing.assert_almost_equal(result, np.array([[0.1, 0.2], [0.3, 0.4]]))

        # Verify API was called correctly
        assert mock_client.embeddings.create.call_count == 2


class TestAzureAIEmbedder:
    @patch("azure.ai.inference.EmbeddingsClient")
    def test_encode(self, mock_ai_client):
        # Set up mock response
        mock_client = MagicMock()
        mock_ai_client.return_value = mock_client

        # Create mock embedding results
        mock_embedding_result1 = MagicMock()
        mock_embedding_result1.embedding = [0.1, 0.2]
        mock_embedding_result2 = MagicMock()
        mock_embedding_result2.embedding = [0.3, 0.4]

        # Create mock response
        mock_response = MagicMock()
        mock_response.data = [mock_embedding_result1, mock_embedding_result2]

        # Configure the mock client to return our mock response
        mock_client.embed.return_value = mock_response

        # Create the embedder and call encode
        embedder = embedders.AzureAIEmbedder(
            api_key="fake_key",
            endpoint="https://fake-endpoint.azure.com/",
            model="text-embedding",
        )
        texts = ["sample text 1", "sample text 2"]
        result = embedder.encode(texts)

        # Verify the result
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)
        np.testing.assert_almost_equal(result, np.array([[0.1, 0.2], [0.3, 0.4]]))

        # Verify API was called correctly
        mock_client.embed.assert_called_once()
        # Check that the deployment name was passed correctly
        args, kwargs = mock_client.embed.call_args
        assert kwargs["model"] == "text-embedding"
        # Check that BatchInput was created with correct number of items
        assert len(kwargs["input"]) == 2

    @patch("azure.ai.inference.EmbeddingsClient")
    def test_model_required(self, mock_ai_client):
        # Verify that model parameter is required
        with pytest.raises(
            ValueError,
            match="No Azure AI model specified.*model='text-embedding-3-small'",
        ):
            embedders.AzureAIEmbedder(
                api_key="fake_key",
                endpoint="https://fake-endpoint.azure.com/",
                model=None,
            )


class TestMistralEmbedder:
    @patch("toponymy.embedding_wrappers.mistralai.client.Mistral")
    def test_encode(self, mock_mistral_client):
        # Set up mock response
        mock_client = MagicMock()
        mock_mistral_client.return_value = mock_client

        mock_data_item1 = MagicMock()
        mock_data_item1.embedding = [0.1, 0.2]
        mock_data_item2 = MagicMock()
        mock_data_item2.embedding = [0.3, 0.4]

        mock_response = MagicMock()
        mock_response.data = [mock_data_item1, mock_data_item2]
        mock_client.embeddings.create.return_value = mock_response

        # Create the embedder and call encode
        embedder = embedders.MistralEmbedder(api_key="fake_key")
        texts = ["sample text 1", "sample text 2"]
        result = embedder.encode(texts)

        # Verify the result
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)
        np.testing.assert_almost_equal(result, np.array([[0.1, 0.2], [0.3, 0.4]]))

        # Verify API was called correctly
        mock_client.embeddings.create.assert_called_once_with(
            model="mistral-embed", inputs=texts
        )


class TestVoyageAIEmbedder:
    @patch("requests.post")
    def test_encode(self, mock_post):
        # Set up mock response
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]
        }
        mock_post.return_value = mock_response

        # Create the embedder and call encode
        embedder = embedders.VoyageAIEmbedder(api_key="fake_key")
        texts = ["sample text 1", "sample text 2"]
        result = embedder.encode(texts)

        # Verify the result
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)
        np.testing.assert_almost_equal(result, np.array([[0.1, 0.2], [0.3, 0.4]]))

        # Verify API was called correctly
        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        assert kwargs["json"]["model"] == "voyage-2"
        assert kwargs["json"]["input"] == texts
    

class TestLiteLLMEmbedder:
    @staticmethod
    def _response(n, dim=3, start=0, reverse=False):
        # Build a fake litellm EmbeddingResponse: each item carries its index and
        # a vector whose first value equals the global text position.
        items = [
            {"object": "embedding", "index": i, "embedding": [float(start + i)] * dim}
            for i in range(n)
        ]
        if reverse:
            items = list(reversed(items))
        response = MagicMock()
        response.data = items
        return response

    def _fake_embedding(self, dim=3, reverse=False):
        def fake(model, input, **kwargs):
            start = fake.seen
            fake.seen += len(input)
            return self._response(len(input), dim=dim, start=start, reverse=reverse)

        fake.seen = 0
        return fake

    @pytest.mark.parametrize("n_texts", [0, 1, 96, 97])
    @patch("litellm.embedding")
    def test_encode_batch_boundaries(self, mock_embedding, n_texts):
        mock_embedding.side_effect = self._fake_embedding()
        embedder = embedders.LiteLLMEmbedder(
            model="cohere/embed-multilingual-v3.0", api_key="fake_key"
        )
        texts = [f"text {i}" for i in range(n_texts)]
        result = embedder.encode(texts)

        assert isinstance(result, np.ndarray)
        assert np.issubdtype(result.dtype, np.floating)
        assert result.shape[0] == n_texts
        if n_texts:
            assert result.shape == (n_texts, 3)
            np.testing.assert_array_equal(result[:, 0], np.arange(n_texts))
        expected_calls = -(-n_texts // 96)  # ceil division
        assert mock_embedding.call_count == expected_calls

    @patch("litellm.embedding")
    def test_results_are_sorted_by_index(self, mock_embedding):
        mock_embedding.side_effect = self._fake_embedding(reverse=True)
        embedder = embedders.LiteLLMEmbedder(
            model="openai/text-embedding-3-small", api_key="k"
        )
        result = embedder.encode(["a", "b", "c"])
        np.testing.assert_array_equal(result[:, 0], [0.0, 1.0, 2.0])

    @patch("litellm.embedding")
    def test_optional_arguments_not_sent_by_default(self, mock_embedding):
        mock_embedding.side_effect = self._fake_embedding()
        embedder = embedders.LiteLLMEmbedder(
            model="openai/text-embedding-3-small", api_key="k"
        )
        embedder.encode(["a"])
        kwargs = mock_embedding.call_args.kwargs
        assert kwargs["model"] == "openai/text-embedding-3-small"
        assert kwargs["input"] == ["a"]
        assert kwargs["api_key"] == "k"
        assert "input_type" not in kwargs
        assert "dimensions" not in kwargs

    @patch("litellm.embedding")
    def test_optional_arguments_passed_on(self, mock_embedding):
        mock_embedding.side_effect = self._fake_embedding()
        embedder = embedders.LiteLLMEmbedder(
            model="cohere/embed-multilingual-v3.0",
            api_key="k",
            api_base="https://proxy.example.com",
            input_type="search_query",
            dimensions=256,
            timeout=30,
            provider_kwargs={"user": "tester"},
        )
        embedder.encode(["a"])
        kwargs = mock_embedding.call_args.kwargs
        assert kwargs["input_type"] == "search_query"
        assert kwargs["dimensions"] == 256
        assert kwargs["timeout"] == 30
        assert kwargs["api_base"] == "https://proxy.example.com"
        assert kwargs["user"] == "tester"

    def test_attributes(self):
        embedder = embedders.LiteLLMEmbedder(
            model="cohere/embed-multilingual-v3.0",
            api_key="k",
            api_base="https://proxy.example.com",
        )
        assert embedder.model == "cohere/embed-multilingual-v3.0"
        assert embedder.base_url == "https://proxy.example.com"
        assert embedder.batch_size == 96

    @patch("litellm.embedding")
    def test_api_key_from_provider_environment_variable(
        self, mock_embedding, monkeypatch
    ):
        monkeypatch.setenv("COHERE_API_KEY", "env_key")
        mock_embedding.side_effect = self._fake_embedding()
        embedder = embedders.LiteLLMEmbedder(model="cohere/embed-multilingual-v3.0")
        embedder.encode(["a"])
        assert mock_embedding.call_args.kwargs["api_key"] == "env_key"

    @patch("litellm.embedding")
    def test_explicit_api_key_wins_over_environment(self, mock_embedding, monkeypatch):
        monkeypatch.setenv("COHERE_API_KEY", "env_key")
        mock_embedding.side_effect = self._fake_embedding()
        embedder = embedders.LiteLLMEmbedder(
            model="cohere/embed-multilingual-v3.0", api_key="explicit"
        )
        embedder.encode(["a"])
        assert mock_embedding.call_args.kwargs["api_key"] == "explicit"

    @patch("litellm.embedding")
    def test_missing_key_is_left_to_litellm(self, mock_embedding, monkeypatch):
        monkeypatch.delenv("COHERE_API_KEY", raising=False)
        mock_embedding.side_effect = self._fake_embedding()
        embedder = embedders.LiteLLMEmbedder(model="cohere/embed-multilingual-v3.0")
        embedder.encode(["a"])
        assert "api_key" not in mock_embedding.call_args.kwargs

    @patch("litellm.embedding")
    def test_wrong_number_of_embeddings_raises(self, mock_embedding):
        mock_embedding.return_value = self._response(1)
        embedder = embedders.LiteLLMEmbedder(
            model="openai/text-embedding-3-small", api_key="k"
        )
        with pytest.raises(ValueError, match="Expected 2 embeddings"):
            embedder.encode(["a", "b"])

    @patch("litellm.embedding")
    def test_items_without_index_are_embedded_one_at_a_time(self, mock_embedding):
        def fake(model, input, **kwargs):
            response = MagicMock()
            response.data = [{"embedding": [float(len(t))]} for t in input]
            return response

        mock_embedding.side_effect = fake
        embedder = embedders.LiteLLMEmbedder(model="someprovider/model", api_key="k")
        result = embedder.encode(["a", "bb", "ccc"])
        np.testing.assert_array_equal(result[:, 0], [1.0, 2.0, 3.0])
        # one batched call, then one call per text
        assert mock_embedding.call_count == 4
