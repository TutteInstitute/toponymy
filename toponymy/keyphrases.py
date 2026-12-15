import numpy as np

from typing import List, Tuple, FrozenSet, Dict, Callable, Any, Optional, Protocol
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from joblib import Parallel, delayed, effective_n_jobs
from functools import reduce
from collections import Counter
from toponymy.annotation import LayerInput, CorpusInput, AnnotationInput
from toponymy.utility_functions import diversify_max_alpha as diversify
from toponymy.embedding_wrappers import TextEmbedderProtocol
from vectorizers.transformers import InformationWeightTransformer
from sklearn.metrics import pairwise_distances
from apricot import SaturatedCoverageSelection, GraphCutSelection
from toponymy.exemplar_texts import FacilityLocationSelection
from toponymy._utils import handle_verbose_params

import scipy.sparse
import numba

from tqdm.auto import tqdm

Ngrammer = Callable[[str], List[str]]

from typing import Union, overload, TypeVar, cast

from warnings import warn


# Define a protocol for objects that behave like Tokenizers
class TokenizerLike(Protocol):
    def encode(self, text: str, *args: Any, **kwargs: Any) -> Any: ...

    def decode(self, ids: Any, *args: Any, **kwargs: Any) -> str: ...


def create_tokenizers_ngrammer(
    tokenizer: TokenizerLike, ngram_range: Tuple[int, int] = (1, 4)
) -> Ngrammer:
    """
    Creates an ngrammer function that uses a tokenizer to tokenize the text and then generates n-grams.

    Parameters
    ----------
    tokenizer : TokenizerLike
        A tokenizer object that has encode and decode methods.
    ngram_range : Tuple[int, int], optional
        The range of n-grams to consider, by default (1, 4).

    Returns
    -------
    Ngrammer
        A function that takes a string and returns a list of n-grams.
    """

    def ngrammer(text: str) -> List[str]:
        encoded = tokenizer.encode(text)
        if isinstance(encoded, list):
            tokens = encoded
        else:
            tokens = encoded.ids
        return [
            tokenizer.decode(tokens[i : i + n])
            for n in range(ngram_range[0], ngram_range[1] + 1)
            for i in range(len(tokens) - n)
        ]

    return ngrammer


def count_docs_ngrams(
    docs: List[str],
    ngrammer: Ngrammer,
    stop_words: FrozenSet[str],
    max_ngrams: int = 250_000,
) -> Dict[str, int]:
    result = {}
    for doc in docs:
        for gram in ngrammer(doc):
            split_gram = gram.split()
            if len(split_gram) > 0 and (
                split_gram[0] in stop_words or split_gram[-1] in stop_words
            ):
                continue
            if gram in result:
                result[gram] += 1
            else:
                result[gram] = 1

    if len(result) > max_ngrams:
        trim_value = np.sort(list(result.values()))[-max_ngrams]
        result = {key: value for key, value in result.items() if value >= trim_value}

    return result


def combine_dicts(
    dict1: Dict[str, int], dict2: Dict[str, int], max_ngrams: int = 250_000
) -> Dict[str, int]:
    result = dict1
    for key in dict2:
        if key in result:
            result[key] += dict2[key]
        else:
            result[key] = dict2[key]

    if len(result) > max_ngrams:
        trim_value = np.sort(list(result.values()))[-max_ngrams]
        result = {key: value for key, value in result.items() if value >= trim_value}
    return result


def _combine_tree_layer(
    dict_list: List[Dict[str, int]], max_ngrams: int = 250_000
) -> List[Dict[str, int]]:
    result = []
    for i in range(0, len(dict_list) - 1, 2):
        result.append(
            combine_dicts(dict_list[i], dict_list[i + 1], max_ngrams=max_ngrams)
        )
    if len(dict_list) % 2 == 1:
        result.append(dict_list[-1])
    return result


def tree_combine_dicts(
    dict_list: List[Dict[str, int]], max_ngrams: int = 250_000
) -> Dict[str, int]:
    while len(dict_list) > 1:
        dict_list = _combine_tree_layer(dict_list, max_ngrams=max_ngrams)
    return dict_list[0]


def build_count_matrix(
    docs: List[str], vocab: Dict[str, int], ngrammer: Ngrammer
) -> scipy.sparse.csr_matrix:
    col_indices = []
    indptr = [0]
    data = []
    for doc in docs:
        ngram_counter = {}
        for gram in ngrammer(doc):
            ngram_idx = vocab.get(gram)
            if ngram_idx is None:
                continue
            if ngram_idx in ngram_counter:
                ngram_counter[ngram_idx] += 1
            else:
                ngram_counter[ngram_idx] = 1

        col_indices.extend(ngram_counter.keys())
        data.extend(ngram_counter.values())
        indptr.append(len(col_indices))

    col_indices = np.asarray(col_indices, dtype=np.int32)
    data = np.asarray(data, dtype=np.int32)
    indptr = np.asarray(indptr, dtype=np.int32)

    X = scipy.sparse.csr_matrix(
        (data, col_indices, indptr), shape=(len(docs), len(vocab))
    )
    X.sort_indices()
    return X


def build_keyphrase_vocabulary(
    objects: List[str],
    ngrammer: Ngrammer,
    max_features: int = 50_000,
    min_occurrences: int = 1,
    stop_words: FrozenSet[str] = ENGLISH_STOP_WORDS,
    n_jobs: int = -1,
    min_chunk_size: int = 20_000,
    verbose: bool = None,
) -> List[str]:
    """
    Builds a keyphrase vocabulary from a list of objects.

    Parameters
    ----------
    objects : List[str]
        A list of objects; for use in building avocabulary this should be string representations of the objects.
    ngrammer : Ngrammer
        A function that takes a string and returns a list of n-grams.
    max_features : int, optional
        The maximum number of features to consider, by default 50_000.
    min_occurrences : int, optional
        The minimum number of occurrences for a keyphrase to be included, by default 1.
    stop_words : FrozenSet[str], optional
        The set of stop words to use, by default sklearn.feature_extraction.text.ENGLISH_STOP_WORDS.
    n_jobs : int, optional
        The number of jobs to use in parallel processing, by default -1. If -1, all available cores are used.
    min_chunk_size : int, optional
        The minimum chunk size for parallel processing, by default 20_000.
    verbose : bool, optional
        Whether to show progress bars and verbose output. If True, shows all output. If False, suppresses all output.

    Returns
    -------
    List[str]
        A keyphrase list of the most commonly occurring keyphrases.
    """
    # count ngrams in parallel with joblib
    n_chunks = effective_n_jobs(n_jobs)
    chunk_size = max((len(objects) // n_chunks) + 1, min_chunk_size)
    n_chunks = len(objects) // chunk_size + 1
    if verbose:
        print(
            f"Chunking into {n_chunks} chunks of size {chunk_size} for keyphrase identification."
        )
    chunked_count_dicts = Parallel(n_jobs=n_chunks)(
        delayed(count_docs_ngrams)(
            objects[i : i + chunk_size],
            ngrammer,
            stop_words,
            max_ngrams=max_features * 10,
        )
        for i in range(0, len(objects), chunk_size)
    )

    if verbose:
        print("Combining count dictionaries ...")
    # Combine dictionaries and count the most common ngrams
    # all_vocab_counts = reduce(combine_dicts, chunked_count_dicts, {})
    all_vocab_counts = tree_combine_dicts(
        chunked_count_dicts, max_ngrams=max_features * 10
    )
    vocab_counter = Counter(all_vocab_counts)
    result = [
        ngram
        for ngram, occurrences in vocab_counter.most_common(max_features)
        if occurrences >= min_occurrences
    ]
    if len(result) == 0:
        raise ValueError(
            "No keyphrases found. Try increasing the max_features parameter or check that there are any re-occuring sections of text."
        )

    return result


def build_keyphrase_count_matrix(
    objects: List[str],
    keyphrases: Dict[str, int],
    ngrammer: Ngrammer,
    n_jobs: int = -1,
    min_chunk_size: int = 20_000,
    verbose: bool = None,
) -> scipy.sparse.spmatrix:
    """
    Builds a count matrix of keyphrases in a list of objects.

    Parameters
    ----------
    objects : List[str]
        A list of objects; for use in building a count matrix this should be string representations of the objects.
    keyphrases : Dict[str, int]
        A dictionary where keys are keyphrases to count in the objects and values are their respective indices.
    ngrammer : Ngrammer
        A function that takes a string and returns a list of n-grams.
    n_jobs : int, optional
        The number of jobs to use in parallel processing, by default -1. If -1, all available cores are used.
    min_chunk_size : int, optional
        The minimum chunk size for parallel processing, by default 20_000.
    verbose : bool, optional
        Whether to show progress bars and verbose output. If True, shows all output. If False, suppresses all output.


    Returns
    -------
    scipy.sparse.spmatrix
        A sparse count matrix of keyphrases in the objects.
    """
    # Handle verbose parameters
    _, verbose_output = handle_verbose_params(verbose=verbose, default_verbose=False)

    # count ngrams in parallel with joblib
    n_chunks = effective_n_jobs(n_jobs)
    chunk_size = max((len(objects) // n_chunks) + 1, min_chunk_size)
    n_chunks = (len(objects) // chunk_size) + 1
    if verbose_output:
        print(
            f"Chunking into {n_chunks} chunks of size {chunk_size} for keyphrase count construction."
        )
    chunked_count_matrices = Parallel(n_jobs=n_chunks)(
        delayed(build_count_matrix)(objects[i : i + chunk_size], keyphrases, ngrammer)
        for i in range(0, len(objects), chunk_size)
    )
    if verbose_output:
        print("Combining count matrix chunks ...")

    # stack the count matrices
    result = scipy.sparse.vstack(chunked_count_matrices)

    return result


def build_object_x_keyphrase_matrix(
    objects: List[str],
    ngram_range: Tuple[int, int] = (1, 4),
    tokenizer: Optional[TokenizerLike] = None,
    token_pattern: str = "(?u)\\b\\w[-'\\w]+\\b",
    max_features: int = 50_000,
    min_occurrences: int = 1,
    stop_words: FrozenSet[str] = ENGLISH_STOP_WORDS,
    n_jobs: int = -1,
    min_chunk_size: int = 20_000,
    verbose: bool = None,
) -> scipy.sparse.spmatrix:
    """
    Builds a count matrix of keyphrases in a list of objects.

    Parameters
    ----------
    objects : List[str]
        A list of objects; for use in building a count matrix this should be string representations of the objects.
    ngram_range : Tuple[int, int], optional
        The range of n-grams to consider, by default (1, 4).
    tokenizer : Optional[TokenizerLike], optional
        A tokenizer object that has encode and decode methods, by default None. If None, a CountVectorizer is used.
    token_pattern : str, optional
        The regular expression pattern to use for tokenization, by default "(?u)\\b\\w[-'\\w]+\\b".
    max_features : int, optional
        The maximum number of features to consider, by default 50_000.
    min_occurrences : int, optional
        The minimum number of occurrences for a keyphrase to be included, by default 1.
    stop_words : FrozenSet[str], optional
        The set of stop words to use, by default sklearn.feature_extraction.text.ENGLISH_STOP_WORDS.
    n_jobs : int, optional
        The number of jobs to use in parallel processing, by default -1. If -1, all available cores are used.
    min_chunk_size : int, optional
        The minimum chunk size for parallel processing, by default 20_000.
    verbose : bool, optional
        Whether to show progress bars and verbose output. If True, shows all output. If False, suppresses all output.

    Returns
    -------
    scipy.sparse.spmatrix
        A sparse count matrix of keyphrases in the objects.
    """
    if tokenizer is None:
        # use Countvectorizer to build an ngram analyzer to ensure compatiability
        cv = CountVectorizer(
            lowercase=True,
            token_pattern=token_pattern,
            ngram_range=ngram_range,
        )
        ngrammer = cv.build_analyzer()
    else:
        ngrammer = create_tokenizers_ngrammer(tokenizer, ngram_range=ngram_range)

    keyphrases = build_keyphrase_vocabulary(
        objects,
        ngrammer=ngrammer,
        max_features=max_features,
        min_occurrences=min_occurrences,
        stop_words=stop_words,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    if verbose:
        print(f"Found {len(keyphrases)} keyphrases.")

    keyphrase_dict = {keyphrase: i for i, keyphrase in enumerate(keyphrases)}
    result = build_keyphrase_count_matrix(
        objects,
        keyphrase_dict,
        ngrammer=ngrammer,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    return result, keyphrases


class KeyphraseBuilder:
    """
    Deprecated: use KeyphraseCorpusProducer and KeyphraseVectorProducer

    A class for building keyphrase count matrices from a list of objects. This can be useful
    as keyphrases can be a more specific way of helping prompt an LLM for a topic name. To
    make use of keyphrases you need to be able to convert objects to text. For basic
    short-text topic modeling, you can use the default settings, which simply assumes
    objects are already short texts. For other kinds of topic modeling you may
    need to provide a function that converts objects to text.

    Parameters
    ----------
    object_to_text : Optional[Callable[[Any], str]], optional
        A function that converts objects to text, by default None. If None, it is assumed that the objects are strings.
        An example of another case would be if objects were images and this function was a
        zero-short image captioning model.

    ngram_range : Tuple[int, int], optional
        The range of n-grams to consider, by default (1, 4).

    tokenizer : Optional[TokenizerLike], optional
        A tokenizer object that has encode and decode methods, by default None. If None, a CountVectorizer is used.

    token_pattern : str, optional
        The regular expression pattern to use for tokenization, by default "(?u)\\b\\w[-'\\w]+\\b".

    max_features : int, optional
        The maximum number of features to consider, by default 50_000.

    min_occurrences : int, optional
        The minimum number of occurrences for a keyphrase to be included, by default 2, so keyphrases have to re-occur.

    stop_words : FrozenSet[str], optional
        The set of stop words to use, by default sklearn.feature_extraction.text.ENGLISH_STOP_WORDS.

    n_jobs : int, optional
        The number of jobs to use in parallel processing, by default -1. If -1, all available cores are used.

    embedder : Optional[TextEmbedderProtocol], optional
        An optional embedder to generate keyphrase vectors, by default None.

    verbose : bool, optional
        Whether to show progress bars and verbose output. If True, shows all output. If False, suppresses all output.

    Attributes
    ----------

    object_x_keyphrase_matrix_ : scipy.sparse.spmatrix
        A sparse count matrix of keyphrases in the objects.

    keyphrase_list_ : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.

    """

    def __init__(
        self,
        object_to_text: Optional[Callable[[Any], str]] = None,
        ngram_range: Tuple[int, int] = (1, 4),
        tokenizer: Optional[TokenizerLike] = None,
        token_pattern: str = "(?u)\\b\\w[-'\\w]+\\b",
        max_features: int = 50_000,
        min_occurrences: int = 2,
        stop_words: FrozenSet[str] = ENGLISH_STOP_WORDS,
        n_jobs: int = -1,
        embedder: Optional[TextEmbedderProtocol] = None,
        verbose: bool = None,
    ):
        self.object_to_text = object_to_text
        self.ngram_range = ngram_range
        self.tokenizer = tokenizer
        self.token_pattern = token_pattern
        self.max_features = max_features
        self.min_occurrences = min_occurrences
        self.stop_words = stop_words
        self.n_jobs = n_jobs
        self.embedder = embedder

        # Handle verbose parameters
        _, self.verbose = handle_verbose_params(verbose=verbose, default_verbose=False)
        warn(
            "KeyphraseBuilder is deprecated and will be removed in a future release. "
            "Use KeyphraseCorpusProducer for the keyphrase matrix and list, and "
            "KeyphraseVectorProducer for the keyphrase vectors.",
            DeprecationWarning,
            stacklevel=2,
        )

    def fit(self, objects: List[Any]):
        if self.object_to_text is None:
            object_texts = objects
        else:
            object_texts = [self.object_to_text(obj) for obj in objects]

        if self.verbose:
            print("Building keyphrase matrix ... ")

        self.object_x_keyphrase_matrix_, self.keyphrase_list_ = (
            build_object_x_keyphrase_matrix(
                object_texts,
                ngram_range=self.ngram_range,
                tokenizer=self.tokenizer,
                token_pattern=self.token_pattern,
                max_features=self.max_features,
                min_occurrences=self.min_occurrences,
                stop_words=self.stop_words,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
            )
        )

        if self.embedder is not None:
            if self.verbose:
                print("Building keyphrase vectors ... ")

            self.keyphrase_vectors_ = self.embedder.encode(
                self.keyphrase_list_,
                show_progress_bar=self.verbose,
            )
        else:
            self.keyphrase_vectors_ = None

        return self

    def fit_transform(
        self, objects: List[Any]
    ) -> Tuple[scipy.sparse.spmatrix, List[str], Optional[np.ndarray]]:
        """
        Fits the KeyphraseBuilder to the objects and returns the object x keyphrase matrix, keyphrase list, and keyphrase vectors.
        """
        self.fit(objects)
        return (
            self.object_x_keyphrase_matrix_,
            self.keyphrase_list_,
            self.keyphrase_vectors_,
        )


def _texts_from_exemplars(n_objects, exemplars, exemplar_original_indices):
    """Each exemplar's text at its object's position, and "" for every other object.

    Raises ValueError if a node's exemplars and indices differ in length, an index
    is outside the corpus, or an object is an exemplar of two nodes.

    Separated out fo r testing purposes.
    """
    texts = [""] * n_objects
    placed = set()
    for node, indices in exemplar_original_indices.items():
        node_texts = exemplars[node]
        if len(indices) != len(node_texts):
            raise ValueError(
                f"{node} has {len(node_texts)} exemplars but {len(indices)} indices"
            )
        for index, text in zip(indices, node_texts):
            index = int(index)
            if not 0 <= index < n_objects:
                raise ValueError(
                    f"exemplar index {index} of {node} is outside the corpus of "
                    f"{n_objects} objects"
                )
            if index in placed:
                raise ValueError(f"object {index} is an exemplar of two nodes")
            placed.add(index)
            texts[index] = text
    return texts


class KeyphraseCorpusProducer:
    """
    A class for building keyphrase count matrices from a list of objects. This can be useful
    as keyphrases can be a more specific way of helping prompt an LLM for a topic name. To
    make use of keyphrases you need to be able to convert objects to text. For basic
    short-text topic modeling, you can use the default settings, which simply assumes
    objects are already short texts. For other kinds of topic modeling you may
    need to provide a function that converts objects to text.

    For text objects, keyphrases come from the objects themselves. For objects that
    aren't text, from the layer 0 exemplars' texts (made by the exemplar
    annotators), with no text for the other objects, which then add nothing to the
    keyphrases.

    - inputs: ``objects``; and, if the objects aren't text, layer 0's ``exemplars``
      and ``exemplar_original_indices``.
    - outputs: ``object_x_keyphrase_matrix``, ``keyphrase_list``.

    Parameters
    ----------
    objects_are_text : bool, optional
        Whether the objects are text, by default True.
    object_to_text : Optional[Callable[[Any], str]], optional
        A function that converts objects to text, by default None. If None, it is assumed that the objects are strings.
        An example of another case would be if objects were images and this function was a
        zero-short image captioning model.

    ngram_range : Tuple[int, int], optional
        The range of n-grams to consider, by default (1, 4).

    tokenizer : Optional[TokenizerLike], optional
        A tokenizer object that has encode and decode methods, by default None. If None, a CountVectorizer is used.

    token_pattern : str, optional
        The regular expression pattern to use for tokenization, by default "(?u)\\b\\w[-'\\w]+\\b".

    max_features : int, optional
        The maximum number of features to consider, by default 50_000.

    min_occurrences : int, optional
        The minimum number of occurrences for a keyphrase to be included, by default 2, so keyphrases have to re-occur.

    stop_words : FrozenSet[str], optional
        The set of stop words to use, by default sklearn.feature_extraction.text.ENGLISH_STOP_WORDS.

    n_jobs : int, optional
        The number of jobs to use in parallel processing, by default -1. If -1, all available cores are used.

    verbose : bool, optional
        Whether to show progress bars and verbose output. If True, shows all output. If False, suppresses all output.

    Outputs
    ----------

    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse count matrix of keyphrases in the objects.

    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.

    """

    @property
    def inputs(self):
        if self.objects_are_text:
            return ("objects",)
        return ("objects", "exemplars", "exemplar_original_indices")

    @property
    def input_specs(self):
        if self.objects_are_text:
            return "corpus"
        layer_0 = AnnotationInput(layers=(0,))
        return {
            "objects": "corpus",
            "exemplars": layer_0,
            "exemplar_original_indices": layer_0,
        }

    outputs = (
        "object_x_keyphrase_matrix",
        "keyphrase_list",
    )

    def __init__(
        self,
        objects_are_text: bool = True,
        object_to_text: Optional[Callable[[Any], str]] = None,
        ngram_range: Tuple[int, int] = (1, 4),
        tokenizer: Optional[TokenizerLike] = None,
        token_pattern: str = "(?u)\\b\\w[-'\\w]+\\b",
        max_features: int = 50_000,
        min_occurrences: int = 2,
        stop_words: FrozenSet[str] = ENGLISH_STOP_WORDS,
        n_jobs: int = -1,
        verbose: bool = None,
    ):
        self.objects_are_text = objects_are_text
        self.object_to_text = object_to_text
        self.ngram_range = ngram_range
        self.tokenizer = tokenizer
        self.token_pattern = token_pattern
        self.max_features = max_features
        self.min_occurrences = min_occurrences
        self.stop_words = stop_words
        self.n_jobs = n_jobs

        # Handle verbose parameters
        _, self.verbose = handle_verbose_params(verbose=verbose, default_verbose=False)

    def produce(self, *, objects, exemplars=None, exemplar_original_indices=None):
        if not self.objects_are_text:
            texts = _texts_from_exemplars(
                len(objects), exemplars, exemplar_original_indices
            )
        else:
            texts = objects
        if self.object_to_text is not None:
            # Kept the name here to replicate KeyphraseBuilder behaviour. Since it runs on
            # text as well, `object_to_text` seems like a misnomer
            texts = [self.object_to_text(text) for text in texts]
        if self.verbose:
            print("Building keyphrase matrix ... ")

        matrix, keyphrases = build_object_x_keyphrase_matrix(
            texts,
            ngram_range=self.ngram_range,
            tokenizer=self.tokenizer,
            token_pattern=self.token_pattern,
            max_features=self.max_features,
            min_occurrences=self.min_occurrences,
            stop_words=self.stop_words,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
        )
        return {"object_x_keyphrase_matrix": matrix, "keyphrase_list": keyphrases}


class KeyphraseVectorProducer:
    """Embed the keyphrase vocabulary.

    - inputs: ``keyphrase_list``.
    - outputs: ``keyphrase_vectors``, one row per keyphrase, in list order.

    Parameters
    ----------
    embedding_model : TextEmbedderProtocol
        The embedding service.
    verbose : bool, optional
        Whether to show progress bars and verbose output. If True, shows all output. If False, suppresses all output.
    """

    inputs = ("keyphrase_list",)
    outputs = ("keyphrase_vectors",)

    def __init__(self, embedding_model, verbose=False):
        self.embedding_model = embedding_model
        self.verbose = verbose

    def produce(self, *, keyphrase_list):
        if self.verbose:
            print("Building keyphrase vectors ... ")

        vectors = np.asarray(
            self.embedding_model.encode(keyphrase_list, show_progress_bar=self.verbose)
        )
        if vectors.shape[0] != len(keyphrase_list):
            raise ValueError(
                f"got {vectors.shape[0]} keyphrase vectors for "
                f"{len(keyphrase_list)} keyphrases"
            )
        return {"keyphrase_vectors": vectors}


@numba.njit(cache=True)
def longest_keyphrases(candidate_keyphrases):  # pragma: no cover
    """
    Builds a list of keyphrases that are not substrings of other keyphrases.
    """
    result = []
    for i, phrase in enumerate(candidate_keyphrases):
        prefixed = " " + phrase
        suffixed = phrase + " "
        for other in candidate_keyphrases:
            if prefixed in other or suffixed in other:
                phrase = other
                prefixed = " " + phrase
                suffixed = phrase + " "

        if phrase not in result:
            candidate_keyphrases[i] = phrase
            result.append(phrase)

    return result


def subset_matrix_and_class_labels(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
) -> Tuple[scipy.sparse.spmatrix, np.ndarray, np.ndarray]:
    # Mask out noise points, and then columns and rows that then have no entries
    count_matrix = object_x_keyphrase_matrix[cluster_label_vector >= 0, :]
    column_mask = np.squeeze(np.asarray(count_matrix.sum(axis=0))) > 0.0
    count_matrix = count_matrix[:, column_mask]
    column_map = np.arange(object_x_keyphrase_matrix.shape[1])[column_mask]
    row_mask = np.squeeze(np.asarray(count_matrix.sum(axis=1))) > 0.0
    count_matrix = count_matrix[row_mask, :]

    # Make a label vector contracted to the appropriate space
    class_labels = cluster_label_vector[cluster_label_vector >= 0][row_mask]

    return count_matrix, class_labels, column_map


def information_weighted_keyphrases(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
    keyphrase_list: List[str],
    keyphrase_vectors: np.ndarray,
    embedding_model: Optional[TextEmbedderProtocol],
    n_keyphrases: int = 16,
    prior_strength: float = 0.1,
    weight_power: float = 2.0,
    max_alpha: float = 1.0,
    min_alpha: float = 0.5,
    alpha_tolerance: float = 0.1,
    verbose: Optional[bool] = None,
    show_progress_bar: Optional[bool] = None,
) -> List[List[str]]:
    """Generates a list of keyphrases for each cluster in a cluster layer.

    Parameters
    ----------
    cluster_label_vector : np.ndarray
        A vector of cluster labels for each object.
    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse matrix of keyphrase counts for each object.
    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.
    keyphrase_vectors : np.ndarray
        An ndarray of keyphrase vectors in the same order as columns in object_x_keyphrase_matrix.
    embedding_model : TextEmbedderProtocol
        A text embedding model for embedding keyphrases.
    n_keyphrases : int, optional
        The number of keyphrases to generate for each cluster, by default 16.
    prior_strength : float, optional
        The strength of the prior for the information weighting, by default 0.1.
    weight_power : float, optional
        The power to raise the information weights to, by default 2.0.
    max_alpha : float, optional
        The alpha parameter for diversifying the keyphrase selection, by default 1.0.
    min_alpha : float, optional
        The minimum alpha parameter for diversifying the keyphrase selection, by default 0.5.
    alpha_tolerance : float, optional
        The tolerance for the alpha parameter when diversifying keyphrases, by default 0.1.
    show_progress_bar : bool, optional
        Whether to show a progress bar for the computation, by default False.

    Returns
    -------
    keyphrases List[List[str]]
        A list of lists of keyphrases for each cluster.
    """
    # Handle verbose parameters
    show_progress_bar_val, _ = handle_verbose_params(
        verbose=verbose, show_progress_bar=show_progress_bar, default_verbose=False
    )

    keyphrase_vector_mapping = {
        keyphrase: vector
        for keyphrase, vector in zip(keyphrase_list, keyphrase_vectors)
        if not np.all(vector == 0.0)
    }
    count_matrix, class_labels, column_map = subset_matrix_and_class_labels(
        cluster_label_vector, object_x_keyphrase_matrix
    )

    iwt = InformationWeightTransformer(
        prior_strength=prior_strength, weight_power=weight_power
    ).fit(count_matrix, class_labels)
    count_matrix.data = np.log(count_matrix.data + 1)
    count_matrix.eliminate_zeros()
    weighted_matrix = iwt.transform(count_matrix)

    result = []
    for cluster_num in tqdm(
        range(cluster_label_vector.max() + 1),
        desc="Generating informative keyphrases",
        disable=not show_progress_bar_val,
        leave=False,
        unit="cluster",
        position=1,
    ):
        # Sum over the cluster; get the top scoring indices
        contrastive_scores = np.squeeze(
            np.asarray(weighted_matrix[class_labels == cluster_num].sum(axis=0))
        )
        if not contrastive_scores.any():
            result.append(["No notable keyphrases"])
            continue

        keyphrases_present_indices = np.where(contrastive_scores > 0)[0]
        keyphrase_weights = contrastive_scores[keyphrases_present_indices]
        keyphrases_present = [
            keyphrase_list[column_map[j]] for j in keyphrases_present_indices
        ]
        # Update keyphrase mapping with present keyphrases it is missing
        missing_keyphrases = [
            keyphrase
            for keyphrase in keyphrases_present
            if keyphrase not in keyphrase_vector_mapping
        ]
        if len(missing_keyphrases) > 0:
            if embedding_model is None:
                raise ValueError(
                    "On demand keyphrase vectorization was requested but no embedding model provided. Please provide an embedding model."
                )
            missing_keyphrase_vectors = embedding_model.encode(
                missing_keyphrases, show_progress_bar=False
            )
            for keyphrase, vector in zip(missing_keyphrases, missing_keyphrase_vectors):
                keyphrase_vector_mapping[keyphrase] = vector

        # Compute the centroid of the keyphrases present in the cluster
        centroid_vector = np.average(
            [keyphrase_vector_mapping[keyphrase] for keyphrase in keyphrases_present],
            weights=keyphrase_weights,
            axis=0,
        )

        chosen_indices = np.argsort(contrastive_scores)[-max((n_keyphrases * 4), 16) :]

        # Map the indices back to the original vocabulary
        chosen_keyphrases = [
            keyphrase_list[column_map[j]]
            for j in reversed(chosen_indices)
            if contrastive_scores[j] > 0
        ]

        # Extract the longest keyphrases, then diversify the selection
        chosen_keyphrases = longest_keyphrases(chosen_keyphrases)
        chosen_vectors = np.asarray(
            [keyphrase_vector_mapping[phrase] for phrase in chosen_keyphrases]
        )
        chosen_indices = diversify(
            centroid_vector,
            chosen_vectors,
            n_keyphrases,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
            tolerance=alpha_tolerance,
        )[:n_keyphrases]
        chosen_keyphrases = [chosen_keyphrases[j] for j in chosen_indices]

        result.append(chosen_keyphrases)

    # Update keyphrase vectors with vectors from the mapping
    for i, keyphrase in enumerate(keyphrase_list):
        if keyphrase in keyphrase_vector_mapping:
            keyphrase_vectors[i] = keyphrase_vector_mapping[keyphrase]

    return result


def _information_weighted_keyphrases(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
    keyphrase_list: List[str],
    keyphrase_vectors: np.ndarray,
    n_keyphrases: int = 16,
    prior_strength: float = 0.1,
    weight_power: float = 2.0,
    max_alpha: float = 1.0,
    min_alpha: float = 0.5,
    alpha_tolerance: float = 0.1,
    verbose: Optional[bool] = None,
) -> List[List[str]]:
    """Generates a list of keyphrases for each cluster in a cluster layer.

    Parameters
    ----------
    cluster_label_vector : np.ndarray
        A vector of cluster labels for each object.
    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse matrix of keyphrase counts for each object.
    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.
    keyphrase_vectors : np.ndarray
        An ndarray of keyphrase vectors in the same order as columns in object_x_keyphrase_matrix.
    n_keyphrases : int, optional
        The number of keyphrases to generate for each cluster, by default 16.
    prior_strength : float, optional
        The strength of the prior for the information weighting, by default 0.1.
    weight_power : float, optional
        The power to raise the information weights to, by default 2.0.
    max_alpha : float, optional
        The alpha parameter for diversifying the keyphrase selection, by default 1.0.
    min_alpha : float, optional
        The minimum alpha parameter for diversifying the keyphrase selection, by default 0.5.
    alpha_tolerance : float, optional
        The tolerance for the alpha parameter when diversifying keyphrases, by default 0.1.
    verbose: bool, optional
        Whether to show a progress bar for the computation, by default False.

    Returns
    -------
    keyphrases List[List[str]]
        A list of lists of keyphrases for each cluster.
    """

    keyphrase_vector_mapping = dict(zip(keyphrase_list, keyphrase_vectors))
    count_matrix, class_labels, column_map = subset_matrix_and_class_labels(
        cluster_label_vector, object_x_keyphrase_matrix
    )

    iwt = InformationWeightTransformer(
        prior_strength=prior_strength, weight_power=weight_power
    ).fit(count_matrix, class_labels)
    count_matrix.data = np.log(count_matrix.data + 1)
    count_matrix.eliminate_zeros()
    weighted_matrix = iwt.transform(count_matrix)

    result = []
    for cluster_num in tqdm(
        range(cluster_label_vector.max() + 1),
        desc="Generating informative keyphrases",
        disable=not verbose,
        leave=False,
        unit="cluster",
        position=1,
    ):
        # Sum over the cluster; get the top scoring indices
        contrastive_scores = np.squeeze(
            np.asarray(weighted_matrix[class_labels == cluster_num].sum(axis=0))
        )
        if not contrastive_scores.any():
            result.append(["No notable keyphrases"])
            continue

        keyphrases_present_indices = np.where(contrastive_scores > 0)[0]
        keyphrase_weights = contrastive_scores[keyphrases_present_indices]
        keyphrases_present = [
            keyphrase_list[column_map[j]] for j in keyphrases_present_indices
        ]

        # Compute the centroid of the keyphrases present in the cluster
        centroid_vector = np.average(
            [keyphrase_vector_mapping[keyphrase] for keyphrase in keyphrases_present],
            weights=keyphrase_weights,
            axis=0,
        )

        chosen_indices = np.argsort(contrastive_scores)[-max((n_keyphrases * 4), 16) :]

        # Map the indices back to the original vocabulary
        chosen_keyphrases = [
            keyphrase_list[column_map[j]]
            for j in reversed(chosen_indices)
            if contrastive_scores[j] > 0
        ]

        # Extract the longest keyphrases, then diversify the selection
        chosen_keyphrases = longest_keyphrases(chosen_keyphrases)
        chosen_vectors = np.asarray(
            [keyphrase_vector_mapping[phrase] for phrase in chosen_keyphrases]
        )
        chosen_indices = diversify(
            centroid_vector,
            chosen_vectors,
            n_keyphrases,
            max_alpha=max_alpha,
            min_alpha=min_alpha,
            tolerance=alpha_tolerance,
        )[:n_keyphrases]
        chosen_keyphrases = [chosen_keyphrases[j] for j in chosen_indices]

        result.append(chosen_keyphrases)

    return result


def _check_keyphrase_corpus(
    object_x_keyphrase_matrix, keyphrase_list, keyphrase_vectors
):
    """Check that the matrix's columns, the keyphrase list and the vectors describe
    the same keyphrases, one each, in the same order."""
    n_keyphrases = len(keyphrase_list)
    if object_x_keyphrase_matrix.shape[1] != n_keyphrases:
        raise ValueError(
            f"the keyphrase matrix has {object_x_keyphrase_matrix.shape[1]} columns "
            f"for {n_keyphrases} keyphrases"
        )
    if len(keyphrase_vectors) != n_keyphrases:
        raise ValueError(
            f"got {len(keyphrase_vectors)} keyphrase vectors for {n_keyphrases} keyphrases"
        )
    if len(set(keyphrase_list)) != n_keyphrases:
        raise ValueError("keyphrase_list has duplicate keyphrases")


def _checked_object_count(matrix, cluster_object_indices):
    n_objects = matrix.shape[0]
    top = max(
        (np.max(ix) for ix in cluster_object_indices.values() if len(ix)),
        default=-1,
    )
    if top >= n_objects:
        raise ValueError(
            f"object index {top} is beyond the {n_objects} rows of the keyphrase "
            "matrix; was the builder fitted on the same corpus?"
        )

    return n_objects


def _cluster_labels(n_objects, cluster_object_indices):
    # Objects in no node of the layer, such as noise, keep label -1
    labels = np.full(n_objects, -1, dtype=np.int64)
    for node, indices in cluster_object_indices.items():
        labels[indices] = node.cluster
    return labels


def _keyphrases_by_node(layer_nodes, keyphrases):
    return {node: list(map(str, keyphrases[node.cluster])) for node in layer_nodes}


class InformationWeightedKeyphraseAnnotator:
    """Select each node's keyphrases by information weighting over its layer.

    A keyphrase scores highly for a node when it is common in that node and rare in
    the other nodes of the layer, so the nodes of a layer are annotated together,
    one layer at a time. A diverse subset of the top scoring keyphrases is kept.
    This is the annotator form of ``information_weighted_keyphrases``.

    Parameters
    ----------
    n_keyphrases : int, optional
        The number of keyphrases to select for each node, by default 16.
    prior_strength : float, optional
        The strength of the prior for the information weighting, by default 0.1.
    weight_power : float, optional
        The power to raise the information weights to, by default 2.0.
    max_alpha : float, optional
        The largest alpha to try when diversifying the selection, by default 1.0.
    min_alpha : float, optional
        The smallest alpha to try when diversifying the selection, by default 0.5.
    alpha_tolerance : float, optional
        The tolerance for the alpha parameter when diversifying, by default 0.1.

    Attributes
    ----------
    inputs : tuple of str
        ``cluster_object_indices``, read for each layer, and the keyphrase corpus,
        read once per run: ``object_x_keyphrase_matrix``, ``keyphrase_list`` and
        ``keyphrase_vectors``, as written by ``KeyphraseCorpusProducer`` and
        ``KeyphraseVectorProducer``.
    outputs : tuple of str
        ``keyphrases``.

    Notes
    -----
    ``keyphrase_vectors`` must have a vector for every keyphrase; it is only read.

    A run must select whole layers, since each node is weighted against the rest of
    its layer; selecting part of a layer raises ``ValueError``.
    """

    inputs = (
        "object_x_keyphrase_matrix",
        "keyphrase_list",
        "keyphrase_vectors",
        "cluster_object_indices",
    )
    outputs = ("keyphrases",)
    input_specs = {
        "object_x_keyphrase_matrix": CorpusInput(),
        "keyphrase_list": CorpusInput(),
        "keyphrase_vectors": CorpusInput(),
        "cluster_object_indices": LayerInput(require_complete=True),
    }
    output_spec = "multinode"

    def __init__(
        self,
        *,
        n_keyphrases: int = 16,
        prior_strength: float = 0.1,
        weight_power: float = 2.0,
        max_alpha: float = 1.0,
        min_alpha: float = 0.5,
        alpha_tolerance: float = 0.1,
    ):
        self.n_keyphrases = n_keyphrases
        self.prior_strength = prior_strength
        self.weight_power = weight_power
        self.max_alpha = max_alpha
        self.min_alpha = min_alpha
        self.alpha_tolerance = alpha_tolerance

    def annotate(
        self,
        layer_nodes,
        *,
        object_x_keyphrase_matrix,
        keyphrase_list,
        keyphrase_vectors,
        cluster_object_indices,
    ):
        """Select keyphrases for the nodes of one layer.

        Parameters
        ----------
        layer_nodes : tuple of NodeId
            The nodes of one layer.
        cluster_object_indices : Mapping[NodeId, array-like]
            For each node of the layer, the positions of its objects in the corpus.

        Returns
        -------
        dict
            ``{"keyphrases": {node: list of str}}``.

        Raises
        ------
        ValueError
            If an object position is beyond the rows of the keyphrase matrix, if
            fewer than two nodes of the layer have objects, or if the keyphrase matrix,
            list and vectors don't describe the same keyphrases
        """
        _check_keyphrase_corpus(
            object_x_keyphrase_matrix, keyphrase_list, keyphrase_vectors
        )
        n_objects = _checked_object_count(
            object_x_keyphrase_matrix, cluster_object_indices
        )
        n_present = sum(1 for ix in cluster_object_indices.values() if len(ix))
        if n_present < 2:
            raise ValueError(
                "information weighting needs at least two nodes with objects in a "
                f"layer, got {n_present}"
            )

        labels = _cluster_labels(n_objects, cluster_object_indices)
        keyphrases = _information_weighted_keyphrases(
            labels,
            object_x_keyphrase_matrix,
            keyphrase_list,
            keyphrase_vectors,
            n_keyphrases=self.n_keyphrases,
            prior_strength=self.prior_strength,
            weight_power=self.weight_power,
            max_alpha=self.max_alpha,
            min_alpha=self.min_alpha,
            alpha_tolerance=self.alpha_tolerance,
            verbose=False,
        )
        return {"keyphrases": _keyphrases_by_node(layer_nodes, keyphrases)}


def central_keyphrases(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
    keyphrase_list: List[str],
    keyphrase_vectors: np.ndarray,
    embedding_model: Optional[TextEmbedderProtocol],
    n_keyphrases: int = 16,
    diversify_alpha: float = 1.0,
    verbose: Optional[bool] = None,
    show_progress_bar: Optional[bool] = None,
):
    """
    Generates a list of keyphrases for each cluster in a cluster layer using the central keyphrase method.

    Parameters
    ----------
    cluster_label_vector : np.ndarray
        A vector of cluster labels for each object.
    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse matrix of keyphrase counts for each object.
    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.
    keyphrase_vectors : np.ndarray
        An ndarray of keyphrase vectors in the same order as columns in object_x_keyphrase_matrix.
    embedding_model : TextEmbedderProtocol
        A text embedding model for embedding keyphrases.
    n_keyphrases : int, optional
        The number of keyphrases to generate for each cluster, by default 16.
    diversify_alpha : float, optional
        The alpha parameter for diversifying the keyphrase selection, by default 1.0.
    show_progress_bar : bool, optional
        Whether to show a progress bar for the computation, by default False.

    Returns
    -------
    keyphrases : List[List[str]]
        A list of lists of keyphrases for each cluster.
    """
    # Handle verbose parameters
    show_progress_bar_val, _ = handle_verbose_params(
        verbose=verbose, show_progress_bar=show_progress_bar, default_verbose=False
    )
    keyphrase_vector_mapping = {
        keyphrase: vector
        for keyphrase, vector in zip(keyphrase_list, keyphrase_vectors)
        if not np.all(vector == 0.0)
    }

    count_matrix, class_labels, column_map = subset_matrix_and_class_labels(
        cluster_label_vector, object_x_keyphrase_matrix
    )

    null_topic = np.mean(keyphrase_vectors, axis=0)

    result = []
    for cluster_num in tqdm(
        range(cluster_label_vector.max() + 1),
        desc="Generating central keyphrases",
        disable=not show_progress_bar_val,
        leave=False,
        unit="cluster",
        position=1,
    ):
        # Sum over the cluster; get the non-zero indices
        cluster_counts = np.squeeze(
            np.asarray(count_matrix[class_labels == cluster_num].sum(axis=0))
        )
        base_candidate_indices = np.where(cluster_counts > 0)[0]

        # Map the indices back to the original vocabulary
        base_candidates = [
            keyphrase_list[column_map[j]] for j in base_candidate_indices
        ]
        # Update keyphrase mapping with present keyphrases it is missing
        missing_keyphrases = [
            keyphrase
            for keyphrase in base_candidates
            if keyphrase not in keyphrase_vector_mapping
        ]
        if len(missing_keyphrases) > 0:
            if embedding_model is None:
                raise ValueError(
                    "On demand keyphrase vectorization was requested but no embedding model provided. Please provide an embedding model."
                )
            missing_keyphrase_vectors = embedding_model.encode(
                missing_keyphrases, show_progress_bar=False
            )
            for keyphrase, vector in zip(missing_keyphrases, missing_keyphrase_vectors):
                keyphrase_vector_mapping[keyphrase] = vector

        base_vectors = (
            np.asarray([keyphrase_vector_mapping[phrase] for phrase in base_candidates])
            - null_topic
        )
        base_weights = cluster_counts[base_candidate_indices]
        centroid = np.average(base_vectors, axis=0, weights=base_weights)

        # Select the central keyphrases as the closest samples to the centroid
        base_distances = pairwise_distances(
            centroid.reshape(1, -1), base_vectors, metric="cosine"
        )
        base_order = np.argsort(base_distances.flatten())

        chosen_keyphrases = [base_candidates[i] for i in base_order[: n_keyphrases**2]]

        # Extract the longest keyphrases, then diversify the selection
        chosen_keyphrases = longest_keyphrases(chosen_keyphrases)
        chosen_vectors = np.asarray(
            [keyphrase_vector_mapping[phrase] for phrase in chosen_keyphrases]
        )
        chosen_indices = diversify(
            centroid,
            chosen_vectors,
            n_keyphrases,
            max_alpha=diversify_alpha,
        )[:n_keyphrases]
        chosen_keyphrases = [chosen_keyphrases[j] for j in chosen_indices]

        result.append(chosen_keyphrases)

    # Update keyphrase vectors with vectors from the mapping
    for i, keyphrase in enumerate(keyphrase_list):
        if keyphrase in keyphrase_vector_mapping:
            keyphrase_vectors[i] = keyphrase_vector_mapping[keyphrase]

    return result


def _central_keyphrases(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
    keyphrase_list: List[str],
    keyphrase_vectors: np.ndarray,
    n_keyphrases: int = 16,
    diversify_alpha: float = 1.0,
    verbose: Optional[bool] = None,
):
    """
    Generates a list of keyphrases for each cluster in a cluster layer using the central keyphrase method.

    Parameters
    ----------
    cluster_label_vector : np.ndarray
        A vector of cluster labels for each object.
    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse matrix of keyphrase counts for each object.
    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.
    keyphrase_vectors : np.ndarray
        An ndarray of keyphrase vectors in the same order as columns in object_x_keyphrase_matrix.
    n_keyphrases : int, optional
        The number of keyphrases to generate for each cluster, by default 16.
    diversify_alpha : float, optional
        The alpha parameter for diversifying the keyphrase selection, by default 1.0.
    verbose : bool, optional
        Whether to show a progress bar for the computation, by default False.

    Returns
    -------
    keyphrases : List[List[str]]
        A list of lists of keyphrases for each cluster.
    """

    keyphrase_vector_mapping = dict(zip(keyphrase_list, keyphrase_vectors))

    count_matrix, class_labels, column_map = subset_matrix_and_class_labels(
        cluster_label_vector, object_x_keyphrase_matrix
    )

    null_topic = np.mean(keyphrase_vectors, axis=0)

    result = []
    for cluster_num in tqdm(
        range(cluster_label_vector.max() + 1),
        desc="Generating central keyphrases",
        disable=not verbose,
        leave=False,
        unit="cluster",
        position=1,
    ):
        # Sum over the cluster; get the non-zero indices
        cluster_counts = np.squeeze(
            np.asarray(count_matrix[class_labels == cluster_num].sum(axis=0))
        )
        base_candidate_indices = np.where(cluster_counts > 0)[0]

        # Map the indices back to the original vocabulary
        base_candidates = [
            keyphrase_list[column_map[j]] for j in base_candidate_indices
        ]

        base_vectors = (
            np.asarray([keyphrase_vector_mapping[phrase] for phrase in base_candidates])
            - null_topic
        )
        base_weights = cluster_counts[base_candidate_indices]
        centroid = np.average(base_vectors, axis=0, weights=base_weights)

        # Select the central keyphrases as the closest samples to the centroid
        base_distances = pairwise_distances(
            centroid.reshape(1, -1), base_vectors, metric="cosine"
        )
        base_order = np.argsort(base_distances.flatten())

        chosen_keyphrases = [base_candidates[i] for i in base_order[: n_keyphrases**2]]

        # Extract the longest keyphrases, then diversify the selection
        chosen_keyphrases = longest_keyphrases(chosen_keyphrases)
        chosen_vectors = np.asarray(
            [keyphrase_vector_mapping[phrase] for phrase in chosen_keyphrases]
        )
        chosen_indices = diversify(
            centroid,
            chosen_vectors,
            n_keyphrases,
            max_alpha=diversify_alpha,
        )[:n_keyphrases]
        chosen_keyphrases = [chosen_keyphrases[j] for j in chosen_indices]

        result.append(chosen_keyphrases)

    return result


class CentralKeyphraseAnnotator:
    """Select each node's keyphrases as those closest to the node's centroid.

    The centroid of a node is the count weighted average of the vectors of the
    keyphrases its objects contain, taken relative to the mean of all keyphrase
    vectors. A diverse subset of the keyphrases closest to it is kept. This is the
    annotator form of ``central_keyphrases``.

    Parameters
    ----------
    n_keyphrases : int, optional
        The number of keyphrases to select for each node, by default 16.
    diversify_alpha : float, optional
        The largest alpha to try when diversifying the selection, by default 1.0.

    Attributes
    ----------
    inputs : tuple of str
        ``cluster_object_indices``, read for each layer, and the keyphrase corpus,
        read once per run: ``object_x_keyphrase_matrix``, ``keyphrase_list`` and
        ``keyphrase_vectors``, as written by ``KeyphraseCorpusProducer`` and
        ``KeyphraseVectorProducer``.
    outputs : tuple of str
        ``keyphrases``.

    Notes
    -----
    A run must select whole layers, since ``central_keyphrases`` takes the cluster
    labels of a whole layer; selecting part of a layer raises ``ValueError``.
    """

    inputs = (
        "object_x_keyphrase_matrix",
        "keyphrase_list",
        "keyphrase_vectors",
        "cluster_object_indices",
    )
    outputs = ("keyphrases",)
    input_specs = {
        "object_x_keyphrase_matrix": CorpusInput(),
        "keyphrase_list": CorpusInput(),
        "keyphrase_vectors": CorpusInput(),
        "cluster_object_indices": LayerInput(require_complete=True),
    }
    output_spec = "multinode"

    def __init__(
        self,
        *,
        n_keyphrases: int = 16,
        diversify_alpha: float = 1.0,
    ):
        self.n_keyphrases = n_keyphrases
        self.diversify_alpha = diversify_alpha

    def annotate(
        self,
        layer_nodes,
        *,
        object_x_keyphrase_matrix,
        keyphrase_list,
        keyphrase_vectors,
        cluster_object_indices,
    ):
        """Select keyphrases for the nodes of one layer.

        Parameters
        ----------
        layer_nodes : tuple of NodeId
            The nodes of one layer.
        cluster_object_indices : Mapping[NodeId, array-like]
            For each node of the layer, the positions of its objects in the corpus.

        Returns
        -------
        dict
            ``{"keyphrases": {node: list of str}}``.

        Raises
        ------
        ValueError
            If an object position is beyond the rows of the keyphrase matrix, or if
            a node of the layer has no objects.
        """
        _check_keyphrase_corpus(
            object_x_keyphrase_matrix, keyphrase_list, keyphrase_vectors
        )
        n_objects = _checked_object_count(
            object_x_keyphrase_matrix, cluster_object_indices
        )
        empty = [node for node, ix in cluster_object_indices.items() if not len(ix)]
        if empty:
            raise ValueError(f"nodes {empty} have no objects to take keyphrases from")

        labels = _cluster_labels(n_objects, cluster_object_indices)
        keyphrases = _central_keyphrases(
            labels,
            object_x_keyphrase_matrix,
            keyphrase_list,
            keyphrase_vectors,
            n_keyphrases=self.n_keyphrases,
            diversify_alpha=self.diversify_alpha,
            verbose=False,
        )
        return {"keyphrases": _keyphrases_by_node(layer_nodes, keyphrases)}


def bm25_keyphrases(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
    keyphrase_list: List[str],
    keyphrase_vectors: np.ndarray,
    embedding_model: Optional[TextEmbedderProtocol],
    n_keyphrases: int = 16,
    k1: float = 1.5,
    b: float = 0.75,
    diversify_alpha: float = 1.0,
    verbose: Optional[bool] = None,
    show_progress_bar: Optional[bool] = None,
) -> List[List[str]]:
    """Generates a list of keyphrases for each cluster in a cluster layer using BM25 for scoring.

    Parameters
    ----------
    cluster_label_vector : np.ndarray
        A vector of cluster labels for each object.
    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse matrix of keyphrase counts for each object.
    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.
    keyphrase_vectors : np.ndarray
        An ndarray of keyphrase vectors in the same order as columns in object_x_keyphrase_matrix.
    embedding_model : TextEmbedderProtocol
        A text embedding model for embedding keyphrases.
    n_keyphrases : int, optional
        The number of keyphrases to generate for each cluster, by default 16.
    k1 : float, optional
        The k1 parameter for BM25, by default 1.5.
    b : float, optional
        The b parameter for BM25, by default 0.75.
    diversify_alpha : float, optional
        The alpha parameter for diversifying the keyphrase selection, by default 1.0.

    Returns
    -------
    keyphrases : List[List[str]]
        A list of lists of keyphrases for each cluster.
    """
    # Handle verbose parameters
    show_progress_bar_val, _ = handle_verbose_params(
        verbose=verbose, show_progress_bar=show_progress_bar, default_verbose=False
    )
    keyphrase_vector_mapping = {
        keyphrase: vector
        for keyphrase, vector in zip(keyphrase_list, keyphrase_vectors)
        if not np.all(vector == 0.0)
    }

    count_matrix, class_labels, column_map = subset_matrix_and_class_labels(
        cluster_label_vector, object_x_keyphrase_matrix
    )

    # Build a class based count matrix
    groupby_matrix = scipy.sparse.csr_matrix(
        (
            np.ones(class_labels.shape[0]),
            (class_labels, np.arange(class_labels.shape[0])),
        ),
        shape=(class_labels.max() + 1, class_labels.shape[0]),
    )
    class_count_matrix = groupby_matrix @ count_matrix

    # Compute BM25 scores for every entry in the matrix
    N = class_count_matrix.shape[0]
    df = (class_count_matrix > 0).sum(axis=0)
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5))

    # Each cluster is one BM25 document, so lengths are per cluster, not per object
    doc_lengths = np.asarray(class_count_matrix.sum(axis=1)).ravel()
    avg_doc_length = doc_lengths.mean()

    for i in range(class_count_matrix.shape[0]):
        tf_array = class_count_matrix.data[
            class_count_matrix.indptr[i] : class_count_matrix.indptr[i + 1]
        ]
        tf_score = tf_array / (
            k1 * ((1 - b) + b * doc_lengths[i] / avg_doc_length) + tf_array
        )
        class_count_matrix.data[
            class_count_matrix.indptr[i] : class_count_matrix.indptr[i + 1]
        ] = tf_score

    bm25_matrix = class_count_matrix.multiply(idf).tocsr()

    # Select the top scoring keyphrases for each cluster based on BM25 scores for the cluster
    result = []
    for cluster_num in tqdm(
        range(cluster_label_vector.max() + 1),
        desc="Generating bm25 keyphrases",
        disable=not show_progress_bar_val,
        leave=False,
        unit="meta-cluster",
        position=1,
    ):
        # Sum over the cluster; get the top scoring indices
        contrastive_scores = bm25_matrix[cluster_num].toarray().flatten()
        if not contrastive_scores.any():
            result.append(["No notable keyphrases"])
            continue

        keyphrases_present_indices = np.where(contrastive_scores > 0)[0]
        keyphrase_weights = contrastive_scores[keyphrases_present_indices]
        keyphrases_present = [
            keyphrase_list[column_map[j]] for j in keyphrases_present_indices
        ]
        # Update keyphrase mapping with present keyphrases it is missing
        missing_keyphrases = [
            keyphrase
            for keyphrase in keyphrases_present
            if keyphrase not in keyphrase_vector_mapping
        ]
        if len(missing_keyphrases) > 0:
            if embedding_model is None:
                raise ValueError(
                    "On demand keyphrase vectorization was requested but no embedding model provided. Please provide an embedding model."
                )
            missing_keyphrase_vectors = embedding_model.encode(
                missing_keyphrases, show_progress_bar=False
            )
            for keyphrase, vector in zip(missing_keyphrases, missing_keyphrase_vectors):
                keyphrase_vector_mapping[keyphrase] = vector

        # Compute the centroid of the keyphrases present in the cluster
        centroid_vector = np.average(
            [keyphrase_vector_mapping[keyphrase] for keyphrase in keyphrases_present],
            weights=keyphrase_weights,
            axis=0,
        )

        chosen_indices = np.argsort(contrastive_scores)[-(n_keyphrases**2) :]

        # Map the indices back to the original vocabulary
        chosen_keyphrases = [
            keyphrase_list[column_map[j]]
            for j in reversed(chosen_indices)
            if contrastive_scores[j] > 0
        ]

        # Extract the longest keyphrases, then diversify the selection
        chosen_keyphrases = longest_keyphrases(chosen_keyphrases)
        chosen_vectors = np.asarray(
            [keyphrase_vector_mapping[phrase] for phrase in chosen_keyphrases]
        )
        chosen_indices = diversify(
            centroid_vector,
            chosen_vectors,
            n_keyphrases,
            max_alpha=diversify_alpha,
        )[:n_keyphrases]
        chosen_keyphrases = [chosen_keyphrases[j] for j in chosen_indices]

        result.append(chosen_keyphrases)

    # Update keyphrase vectors with vectors from the mapping
    for i, keyphrase in enumerate(keyphrase_list):
        if keyphrase in keyphrase_vector_mapping:
            keyphrase_vectors[i] = keyphrase_vector_mapping[keyphrase]

    return result


def _bm25_keyphrases(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
    keyphrase_list: List[str],
    keyphrase_vectors: np.ndarray,
    n_keyphrases: int = 16,
    k1: float = 1.5,
    b: float = 0.75,
    diversify_alpha: float = 1.0,
    verbose: Optional[bool] = None,
) -> List[List[str]]:
    """Generates a list of keyphrases for each cluster in a cluster layer using BM25 for scoring.

    Parameters
    ----------
    cluster_label_vector : np.ndarray
        A vector of cluster labels for each object.
    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse matrix of keyphrase counts for each object.
    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.
    keyphrase_vectors : np.ndarray
        An ndarray of keyphrase vectors in the same order as columns in object_x_keyphrase_matrix.
    embedding_model : TextEmbedderProtocol
        A text embedding model for embedding keyphrases.
    n_keyphrases : int, optional
        The number of keyphrases to generate for each cluster, by default 16.
    k1 : float, optional
        The k1 parameter for BM25, by default 1.5.
    b : float, optional
        The b parameter for BM25, by default 0.75.
    diversify_alpha : float, optional
        The alpha parameter for diversifying the keyphrase selection, by default 1.0.

    Returns
    -------
    keyphrases : List[List[str]]
        A list of lists of keyphrases for each cluster.
    """
    keyphrase_vector_mapping = dict(zip(keyphrase_list, keyphrase_vectors))

    count_matrix, class_labels, column_map = subset_matrix_and_class_labels(
        cluster_label_vector, object_x_keyphrase_matrix
    )

    # Build a class based count matrix
    groupby_matrix = scipy.sparse.csr_matrix(
        (
            np.ones(class_labels.shape[0]),
            (class_labels, np.arange(class_labels.shape[0])),
        ),
        shape=(class_labels.max() + 1, class_labels.shape[0]),
    )
    class_count_matrix = groupby_matrix @ count_matrix

    # Compute BM25 scores for every entry in the matrix
    N = class_count_matrix.shape[0]
    df = (class_count_matrix > 0).sum(axis=0)
    idf = np.log(1 + (N - df + 0.5) / (df + 0.5))

    # Each cluster is one BM25 document, so lengths are per cluster, not per object
    doc_lengths = np.asarray(class_count_matrix.sum(axis=1)).ravel()
    avg_doc_length = doc_lengths.mean()

    for i in range(class_count_matrix.shape[0]):
        tf_array = class_count_matrix.data[
            class_count_matrix.indptr[i] : class_count_matrix.indptr[i + 1]
        ]
        tf_score = tf_array / (
            k1 * ((1 - b) + b * doc_lengths[i] / avg_doc_length) + tf_array
        )
        class_count_matrix.data[
            class_count_matrix.indptr[i] : class_count_matrix.indptr[i + 1]
        ] = tf_score

    bm25_matrix = class_count_matrix.multiply(idf).tocsr()

    # Select the top scoring keyphrases for each cluster based on BM25 scores for the cluster
    result = []
    for cluster_num in tqdm(
        range(cluster_label_vector.max() + 1),
        desc="Generating bm25 keyphrases",
        disable=not verbose,
        leave=False,
        unit="meta-cluster",
        position=1,
    ):
        # Sum over the cluster; get the top scoring indices
        contrastive_scores = bm25_matrix[cluster_num].toarray().flatten()
        if not contrastive_scores.any():
            result.append(["No notable keyphrases"])
            continue

        keyphrases_present_indices = np.where(contrastive_scores > 0)[0]
        keyphrase_weights = contrastive_scores[keyphrases_present_indices]
        keyphrases_present = [
            keyphrase_list[column_map[j]] for j in keyphrases_present_indices
        ]

        # Compute the centroid of the keyphrases present in the cluster
        centroid_vector = np.average(
            [keyphrase_vector_mapping[keyphrase] for keyphrase in keyphrases_present],
            weights=keyphrase_weights,
            axis=0,
        )

        chosen_indices = np.argsort(contrastive_scores)[-(n_keyphrases**2) :]

        # Map the indices back to the original vocabulary
        chosen_keyphrases = [
            keyphrase_list[column_map[j]]
            for j in reversed(chosen_indices)
            if contrastive_scores[j] > 0
        ]

        # Extract the longest keyphrases, then diversify the selection
        chosen_keyphrases = longest_keyphrases(chosen_keyphrases)
        chosen_vectors = np.asarray(
            [keyphrase_vector_mapping[phrase] for phrase in chosen_keyphrases]
        )
        chosen_indices = diversify(
            centroid_vector,
            chosen_vectors,
            n_keyphrases,
            max_alpha=diversify_alpha,
        )[:n_keyphrases]
        chosen_keyphrases = [chosen_keyphrases[j] for j in chosen_indices]

        result.append(chosen_keyphrases)

    return result


class BM25KeyphraseAnnotator:
    """Select each node's keyphrases by their BM25 score against the rest of its layer.

    Each node of a layer is treated as one document made of its objects' keyphrases,
    and BM25 scores a keyphrase highly for a node when it is frequent in that node and
    found in few other nodes of the layer, so the nodes of a layer are annotated
    together, one layer at a time. A diverse subset of the top scoring keyphrases is
    kept. This is the annotator form of ``bm25_keyphrases``.

    Parameters
    ----------
    n_keyphrases : int, optional
        The number of keyphrases to select for each node, by default 16.
    k1 : float, optional
        The k1 parameter of BM25, by default 1.5.
    b : float, optional
        The b parameter of BM25, by default 0.75.
    diversify_alpha : float, optional
        The largest alpha to try when diversifying the selection, by default 1.0.

    Attributes
    ----------
    inputs : tuple of str
        ``cluster_object_indices``, read for each layer, and the keyphrase corpus,
        read once per run: ``object_x_keyphrase_matrix``, ``keyphrase_list`` and
        ``keyphrase_vectors``, as written by ``KeyphraseCorpusProducer`` and
        ``KeyphraseVectorProducer``.
    outputs : tuple of str
        ``keyphrases``.

    Notes
    -----
    A run must select whole layers, since each node is scored against the rest of
    its layer; selecting part of a layer raises ``ValueError``.
    """

    inputs = (
        "object_x_keyphrase_matrix",
        "keyphrase_list",
        "keyphrase_vectors",
        "cluster_object_indices",
    )

    outputs = ("keyphrases",)
    input_specs = {
        "object_x_keyphrase_matrix": CorpusInput(),
        "keyphrase_list": CorpusInput(),
        "keyphrase_vectors": CorpusInput(),
        "cluster_object_indices": LayerInput(require_complete=True),
    }
    output_spec = "multinode"

    def __init__(
        self,
        *,
        n_keyphrases: int = 16,
        k1: float = 1.5,
        b: float = 0.75,
        diversify_alpha: float = 1.0,
    ):
        self.n_keyphrases = n_keyphrases
        self.k1 = k1
        self.b = b
        self.diversify_alpha = diversify_alpha

    def annotate(
        self,
        layer_nodes,
        *,
        object_x_keyphrase_matrix,
        keyphrase_list,
        keyphrase_vectors,
        cluster_object_indices,
    ):
        """Select keyphrases for the nodes of one layer.

        Parameters
        ----------
        layer_nodes : tuple of NodeId
            The nodes of one layer.
        cluster_object_indices : Mapping[NodeId, array-like]
            For each node of the layer, the positions of its objects in the corpus.

        Returns
        -------
        dict
            ``{"keyphrases": {node: list of str}}``.

        Raises
        ------
        ValueError
            If an object position is beyond the rows of the keyphrase matrix.
        """
        _check_keyphrase_corpus(
            object_x_keyphrase_matrix, keyphrase_list, keyphrase_vectors
        )
        n_objects = _checked_object_count(
            object_x_keyphrase_matrix, cluster_object_indices
        )

        labels = _cluster_labels(n_objects, cluster_object_indices)
        keyphrases = _bm25_keyphrases(
            labels,
            object_x_keyphrase_matrix,
            keyphrase_list,
            keyphrase_vectors,
            n_keyphrases=self.n_keyphrases,
            k1=self.k1,
            b=self.b,
            diversify_alpha=self.diversify_alpha,
            verbose=False,
        )
        return {"keyphrases": _keyphrases_by_node(layer_nodes, keyphrases)}


def submodular_selection_information_keyphrases(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
    keyphrase_list: List[str],
    keyphrase_vectors: np.ndarray,
    embedding_model: Optional[TextEmbedderProtocol],
    n_keyphrases: int = 16,
    prior_strength: float = 0.01,
    weight_power: float = 2.0,
    submodular_function: str = "saturated_coverage",
    verbose: Optional[bool] = None,
    show_progress_bar: Optional[bool] = None,
) -> List[List[str]]:
    """Generates a list of keyphrases for each cluster in a cluster layer using saturated coverage information.

    Parameters
    ----------
    cluster_label_vector : np.ndarray
        A vector of cluster labels for each object.
    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse matrix of keyphrase counts for each object.
    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.
    keyphrase_vectors : np.ndarray
        An ndarray of keyphrase vectors in the same order as columns in object_x_keyphrase_matrix.
    embedding_model : TextEmbedderProtocol
        A text embedding model for embedding keyphrases.
    n_keyphrases : int, optional
        The number of keyphrases to generate for each cluster, by default 16.
    prior_strength : float, optional
        The strength of the prior for the information weighting, by default 0.1.
    weight_power : float, optional
        The power to raise the information weights to, by default 2.0.
    submodular_function : str, optional
        The submodular function to use for keyphrase selection, by default "saturated_coverage".
        Can be one of "facility_location", "saturated_coverage", or "graph_cut".
    show_progress_bar : bool, optional
        Whether to show a progress bar for the computation, by default False.

    Returns
    -------
    keyphrases : List[List[str]]
        A list of lists of keyphrases for each cluster.
    """
    # Handle verbose parameters
    show_progress_bar_val, _ = handle_verbose_params(
        verbose=verbose, show_progress_bar=show_progress_bar, default_verbose=False
    )
    keyphrase_vector_mapping = {
        keyphrase: vector
        for keyphrase, vector in zip(keyphrase_list, keyphrase_vectors)
        if not np.all(vector == 0.0)
    }
    count_matrix, class_labels, column_map = subset_matrix_and_class_labels(
        cluster_label_vector, object_x_keyphrase_matrix
    )
    central_vector = keyphrase_vectors.mean(axis=0)

    iwt = InformationWeightTransformer(
        prior_strength=prior_strength, weight_power=weight_power
    ).fit(count_matrix, class_labels)
    count_matrix.data = np.log(count_matrix.data + 1)
    count_matrix.eliminate_zeros()
    weighted_matrix = iwt.transform(count_matrix)
    if submodular_function == "facility_location":
        selector = FacilityLocationSelection(
            n_keyphrases, metric="cosine", optimizer="lazy"
        )
    elif submodular_function == "graph_cut":
        selector = GraphCutSelection(n_keyphrases, metric="cosine", optimizer="lazy")
    elif submodular_function == "saturated_coverage":
        selector = SaturatedCoverageSelection(
            n_keyphrases, metric="cosine", optimizer="lazy"
        )
    else:
        raise ValueError(
            f"Unknown submodular function {submodular_function}. Must be one of 'facility_location', 'saturated_coverage', or 'graph_cut'."
        )

    result = []
    for cluster_num in tqdm(
        range(cluster_label_vector.max() + 1),
        desc="Generating saturated coverage keyphrases",
        disable=not show_progress_bar_val,
        leave=False,
        unit="cluster",
        position=1,
    ):
        # Sum over the cluster; get the top scoring indices
        contrastive_scores = np.squeeze(
            np.asarray(weighted_matrix[class_labels == cluster_num].sum(axis=0))
        )
        if not contrastive_scores.any():
            result.append(["No notable keyphrases"])
            continue

        keyphrases_present_indices = np.where(contrastive_scores > 0)[0]
        keyphrase_weights = contrastive_scores[keyphrases_present_indices]
        candidate_keyphrases = np.asarray(
            [keyphrase_list[column_map[j]] for j in keyphrases_present_indices]
        )
        # Update keyphrase mapping with present keyphrases it is missing
        missing_keyphrases = [
            keyphrase
            for keyphrase in candidate_keyphrases
            if keyphrase not in keyphrase_vector_mapping
        ]
        if len(missing_keyphrases) > 0:
            if embedding_model is None:
                raise ValueError(
                    "On demand keyphrase vectorization was requested but no embedding model provided. Please provide an embedding model."
                )
            missing_keyphrase_vectors = embedding_model.encode(
                missing_keyphrases, show_progress_bar=False
            )
            for keyphrase, vector in zip(missing_keyphrases, missing_keyphrase_vectors):
                keyphrase_vector_mapping[keyphrase] = vector

        if len(candidate_keyphrases) >= n_keyphrases:
            keyphrase_costs = 1.0 - (
                keyphrase_weights / (0.01 + keyphrase_weights.max())
            )
            candidate_vectors = (
                np.asarray(
                    [
                        keyphrase_vector_mapping[phrase]
                        for phrase in candidate_keyphrases
                    ]
                )
                - central_vector
            )

            _, chosen_keyphrases = selector.fit_transform(
                X=candidate_vectors, y=candidate_keyphrases, sample_cost=keyphrase_costs
            )
            chosen_keyphrases = chosen_keyphrases[:n_keyphrases]
        else:
            # If there are not enough keyphrases, just take the top n_keyphrases
            chosen_indices = np.argsort(contrastive_scores[contrastive_scores > 0])
            chosen_keyphrases = [
                candidate_keyphrases[j] for j in reversed(chosen_indices)
            ]

        result.append(chosen_keyphrases)

    # Update keyphrase vectors with vectors from the mapping
    for i, keyphrase in enumerate(keyphrase_list):
        if keyphrase in keyphrase_vector_mapping:
            keyphrase_vectors[i] = keyphrase_vector_mapping[keyphrase]

    return result


def _submodular_selection_information_keyphrases(
    cluster_label_vector: np.ndarray,
    object_x_keyphrase_matrix: scipy.sparse.spmatrix,
    keyphrase_list: List[str],
    keyphrase_vectors: np.ndarray,
    n_keyphrases: int = 16,
    prior_strength: float = 0.01,
    weight_power: float = 2.0,
    submodular_function: str = "saturated_coverage",
    verbose: Optional[bool] = None,
) -> List[List[str]]:
    """Generates a list of keyphrases for each cluster in a cluster layer using saturated coverage information.

    Parameters
    ----------
    cluster_label_vector : np.ndarray
        A vector of cluster labels for each object.
    object_x_keyphrase_matrix : scipy.sparse.spmatrix
        A sparse matrix of keyphrase counts for each object.
    keyphrase_list : List[str]
        A list of keyphrases in the same order as columns in object_x_keyphrase_matrix.
    keyphrase_vectors : np.ndarray
        An ndarray of keyphrase vectors in the same order as columns in object_x_keyphrase_matrix.
    embedding_model : TextEmbedderProtocol
        A text embedding model for embedding keyphrases.
    n_keyphrases : int, optional
        The number of keyphrases to generate for each cluster, by default 16.
    prior_strength : float, optional
        The strength of the prior for the information weighting, by default 0.1.
    weight_power : float, optional
        The power to raise the information weights to, by default 2.0.
    submodular_function : str, optional
        The submodular function to use for keyphrase selection, by default "saturated_coverage".
        Can be one of "facility_location", "saturated_coverage", or "graph_cut".
    show_progress_bar : bool, optional
        Whether to show a progress bar for the computation, by default False.

    Returns
    -------
    keyphrases : List[List[str]]
        A list of lists of keyphrases for each cluster.
    """

    keyphrase_vector_mapping = dict(zip(keyphrase_list, keyphrase_vectors))
    count_matrix, class_labels, column_map = subset_matrix_and_class_labels(
        cluster_label_vector, object_x_keyphrase_matrix
    )
    central_vector = keyphrase_vectors.mean(axis=0)

    iwt = InformationWeightTransformer(
        prior_strength=prior_strength, weight_power=weight_power
    ).fit(count_matrix, class_labels)
    count_matrix.data = np.log(count_matrix.data + 1)
    count_matrix.eliminate_zeros()
    weighted_matrix = iwt.transform(count_matrix)
    if submodular_function == "facility_location":
        selector = FacilityLocationSelection(
            n_keyphrases, metric="cosine", optimizer="lazy"
        )
    elif submodular_function == "graph_cut":
        selector = GraphCutSelection(n_keyphrases, metric="cosine", optimizer="lazy")
    elif submodular_function == "saturated_coverage":
        selector = SaturatedCoverageSelection(
            n_keyphrases, metric="cosine", optimizer="lazy"
        )
    else:
        raise ValueError(
            f"Unknown submodular function {submodular_function}. Must be one of 'facility_location', 'saturated_coverage', or 'graph_cut'."
        )

    result = []
    for cluster_num in tqdm(
        range(cluster_label_vector.max() + 1),
        desc="Generating saturated coverage keyphrases",
        disable=not verbose,
        leave=False,
        unit="cluster",
        position=1,
    ):
        # Sum over the cluster; get the top scoring indices
        contrastive_scores = np.squeeze(
            np.asarray(weighted_matrix[class_labels == cluster_num].sum(axis=0))
        )
        if not contrastive_scores.any():
            result.append(["No notable keyphrases"])
            continue

        keyphrases_present_indices = np.where(contrastive_scores > 0)[0]
        keyphrase_weights = contrastive_scores[keyphrases_present_indices]
        candidate_keyphrases = np.asarray(
            [keyphrase_list[column_map[j]] for j in keyphrases_present_indices]
        )

        if len(candidate_keyphrases) >= n_keyphrases:
            keyphrase_costs = 1.0 - (
                keyphrase_weights / (0.01 + keyphrase_weights.max())
            )
            candidate_vectors = (
                np.asarray(
                    [
                        keyphrase_vector_mapping[phrase]
                        for phrase in candidate_keyphrases
                    ]
                )
                - central_vector
            )

            _, chosen_keyphrases = selector.fit_transform(
                X=candidate_vectors, y=candidate_keyphrases, sample_cost=keyphrase_costs
            )
            chosen_keyphrases = chosen_keyphrases[:n_keyphrases]
        else:
            # If there are not enough keyphrases, just take the top n_keyphrases
            chosen_indices = np.argsort(contrastive_scores[contrastive_scores > 0])
            chosen_keyphrases = [
                candidate_keyphrases[j] for j in reversed(chosen_indices)
            ]

        result.append(chosen_keyphrases)

    return result


class SubmodularKeyphraseAnnotator:
    """Select each node's keyphrases by submodular selection over information weights.

    Keyphrases are weighted as in ``InformationWeightedKeyphraseAnnotator``: common in
    the node and rare in the other nodes of its layer. A submodular function then picks
    a set of keyphrases that covers the node's weighted keyphrases without repeating
    itself. The nodes of a layer are annotated together, one layer at a time. This is
    the annotator form of ``submodular_selection_information_keyphrases``.

    Parameters
    ----------
    n_keyphrases : int, optional
        The number of keyphrases to select for each node, by default 16.
    prior_strength : float, optional
        The strength of the prior for the information weighting, by default 0.01.
    weight_power : float, optional
        The power to raise the information weights to, by default 2.0.
    submodular_function : str, optional
        One of ``"saturated_coverage"`` (the default), ``"facility_location"`` or
        ``"graph_cut"``.

    Attributes
    ----------
    inputs : tuple of str
        ``cluster_object_indices``, read for each layer, and the keyphrase corpus,
        read once per run: ``object_x_keyphrase_matrix``, ``keyphrase_list`` and
        ``keyphrase_vectors``, as written by ``KeyphraseCorpusProducer`` and
        ``KeyphraseVectorProducer``.
    outputs : tuple of str
        ``keyphrases``.

    Notes
    -----

    A run must select whole layers, since each node is weighted against the rest of
    its layer; selecting part of a layer raises ``ValueError``.
    """

    inputs = (
        "object_x_keyphrase_matrix",
        "keyphrase_list",
        "keyphrase_vectors",
        "cluster_object_indices",
    )
    outputs = ("keyphrases",)
    input_specs = {
        "object_x_keyphrase_matrix": CorpusInput(),
        "keyphrase_list": CorpusInput(),
        "keyphrase_vectors": CorpusInput(),
        "cluster_object_indices": LayerInput(require_complete=True),
    }
    output_spec = "multinode"
    submodular_functions = ("saturated_coverage", "facility_location", "graph_cut")

    def __init__(
        self,
        *,
        n_keyphrases: int = 16,
        prior_strength: float = 0.01,
        weight_power: float = 2.0,
        submodular_function: str = "saturated_coverage",
    ):
        if submodular_function not in self.submodular_functions:
            raise ValueError(
                f"unknown submodular_function {submodular_function!r}; use one of "
                f"{self.submodular_functions}"
            )

        self.n_keyphrases = n_keyphrases
        self.prior_strength = prior_strength
        self.weight_power = weight_power
        self.submodular_function = submodular_function

    def annotate(
        self,
        layer_nodes,
        *,
        object_x_keyphrase_matrix,
        keyphrase_list,
        keyphrase_vectors,
        cluster_object_indices,
    ):
        """Select keyphrases for the nodes of one layer.

        Parameters
        ----------
        layer_nodes : tuple of NodeId
            The nodes of one layer.
        cluster_object_indices : Mapping[NodeId, array-like]
            For each node of the layer, the positions of its objects in the corpus.

        Returns
        -------
        dict
            ``{"keyphrases": {node: list of str}}``.

        Raises
        ------
        ValueError
            If an object position is beyond the rows of the keyphrase matrix.
        """
        _check_keyphrase_corpus(
            object_x_keyphrase_matrix, keyphrase_list, keyphrase_vectors
        )
        n_objects = _checked_object_count(
            object_x_keyphrase_matrix, cluster_object_indices
        )

        labels = _cluster_labels(n_objects, cluster_object_indices)
        keyphrases = _submodular_selection_information_keyphrases(
            labels,
            object_x_keyphrase_matrix,
            keyphrase_list,
            keyphrase_vectors,
            n_keyphrases=self.n_keyphrases,
            prior_strength=self.prior_strength,
            weight_power=self.weight_power,
            submodular_function=self.submodular_function,
            verbose=False,
        )
        return {"keyphrases": _keyphrases_by_node(layer_nodes, keyphrases)}
