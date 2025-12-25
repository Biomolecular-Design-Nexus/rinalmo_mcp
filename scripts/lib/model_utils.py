"""
Model utilities for RiNALMo MCP scripts.

These functions provide lazy loading and simplified access to RiNALMo models.
"""

import sys
import torch
from pathlib import Path
from typing import Tuple, Optional, Any


# Cache for loaded models to avoid reloading
_MODEL_CACHE = {}
_REPO_PATH = None


def get_repo_path() -> Path:
    """Get the path to the RiNALMo repository."""
    global _REPO_PATH
    if _REPO_PATH is None:
        # Look for repo relative to script location
        script_dir = Path(__file__).parent.parent.parent  # scripts/lib -> scripts -> root
        repo_path = script_dir / "repo" / "RiNALMo"
        if not repo_path.exists():
            raise FileNotFoundError(f"RiNALMo repo not found at: {repo_path}")
        _REPO_PATH = repo_path
    return _REPO_PATH


def lazy_import_rinalmo():
    """Lazy import of RiNALMo modules."""
    repo_path = get_repo_path()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    try:
        from rinalmo.pretrained import get_pretrained_model
        from rinalmo.data.alphabet import Alphabet as RepoAlphabet
        return get_pretrained_model, RepoAlphabet
    except ImportError as e:
        raise ImportError(f"Failed to import RiNALMo: {e}")


def get_rinalmo_model(
    model_name: str = "giga-v1",
    device: Optional[str] = None,
    force_reload: bool = False,
    use_mock: bool = False
) -> Tuple[Any, Any]:
    """
    Load RiNALMo pretrained model with caching.

    Args:
        model_name: Name of the pretrained model
        device: Device to load model on (auto-detected if None)
        force_reload: Force reload even if cached

    Returns:
        Tuple of (model, alphabet)
    """
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    cache_key = f"{model_name}_{device}"

    if not force_reload and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    # Mock mode - return fake model and alphabet
    if use_mock:
        print("🎭 Using mock RiNALMo model for testing")

        # Create a simple mock model
        class MockModel:
            def __init__(self):
                self.device = device
                # Create a simple linear layer that returns random embeddings
                self.embedding_dim = 640  # RiNALMo embedding dimension
                self.mock_layer = torch.nn.Linear(1, self.embedding_dim)

            def __call__(self, batch):
                # Handle both tensor input and dictionary input
                if isinstance(batch, torch.Tensor):
                    # Direct tensor input: [batch_size, seq_len]
                    batch_size, max_len = batch.shape
                    embeddings = torch.randn(batch_size, max_len, self.embedding_dim)
                    return {'representation': embeddings, 'last_hidden_states': embeddings}
                elif isinstance(batch, dict) and 'seq' in batch:
                    # Dictionary input with sequences
                    batch_size = len(batch['seq'])
                    max_len = max(len(seq) for seq in batch['seq'])
                    embeddings = torch.randn(batch_size, max_len, self.embedding_dim)
                    return {'representation': embeddings, 'last_hidden_states': embeddings}
                else:
                    # Fallback - assume single sequence
                    embeddings = torch.randn(1, 100, self.embedding_dim)  # Default length 100
                    return {'representation': embeddings, 'last_hidden_states': embeddings}

            def to(self, device):
                self.device = device
                return self

            def eval(self):
                return self

        # Create mock alphabet
        class MockAlphabet:
            def __init__(self):
                # Standard RNA alphabet
                self.standard_tokens = ['A', 'U', 'G', 'C']
                self.all_tokens = ['<null_1>', '<pad>', '<eos>', '<unk>'] + self.standard_tokens
                self.tok_to_idx = {tok: i for i, tok in enumerate(self.all_tokens)}
                self.prepend_bos = False
                self.append_eos = True

            def encode(self, seq):
                # Convert sequence to token indices
                tokens = list(seq.upper())
                indices = [self.tok_to_idx.get(tok, self.tok_to_idx['<unk>']) for tok in tokens]
                if self.append_eos:
                    indices.append(self.tok_to_idx['<eos>'])
                return torch.tensor(indices)

            def batch_tokenize(self, sequences, device='cpu'):
                # Batch tokenize sequences for mock processing
                tokenized = []
                for seq in sequences:
                    tokens = self.encode(seq)
                    tokenized.append(tokens)

                # Pad sequences to same length
                max_len = max(len(t) for t in tokenized)
                padded = torch.zeros(len(tokenized), max_len, dtype=torch.long)
                for i, tokens in enumerate(tokenized):
                    padded[i, :len(tokens)] = tokens

                return padded.to(device)

        model = MockModel().to(device)
        alphabet = MockAlphabet()

        # Cache the mock model
        _MODEL_CACHE[cache_key] = (model, alphabet)
        return model, alphabet

    # Lazy import (only if not using mock)
    get_pretrained_model, _ = lazy_import_rinalmo()

    # Load model
    model, alphabet = get_pretrained_model(model_name=model_name)
    model = model.to(device=device)
    model.eval()

    # Cache the model
    _MODEL_CACHE[cache_key] = (model, alphabet)

    return model, alphabet


def lazy_load_downstream_head(
    head_type: str,
    model_config: Optional[dict] = None,
    use_mock: bool = False,
    **kwargs
) -> Any:
    """
    Lazy load downstream prediction heads.

    Args:
        head_type: Type of head ('SecStructPredictionHead', 'ncRNAClassificationHead', etc.)
        model_config: Model configuration dict
        **kwargs: Additional arguments for the head

    Returns:
        Instantiated prediction head
    """
    # Mock mode - return fake prediction heads
    if use_mock:
        print(f"🎭 Using mock {head_type} for testing")

        # Create mock prediction heads
        class MockPredictionHead:
            def __init__(self, head_type):
                self.head_type = head_type
                self.device = 'cpu'

            def __call__(self, embeddings):
                batch_size, seq_len = embeddings.shape[:2]

                if self.head_type == 'SecStructPredictionHead':
                    # Return mock base pair probability matrix
                    return torch.rand(batch_size, seq_len, seq_len)
                elif 'Classification' in self.head_type:
                    # Return mock classification logits
                    num_classes = 2  # Binary classification
                    return torch.rand(batch_size, num_classes)
                else:
                    # Generic prediction output
                    return torch.rand(batch_size, seq_len)

            def to(self, device):
                self.device = device
                return self

            def eval(self):
                return self

        return MockPredictionHead(head_type)

    # Lazy import (only if not using mock)
    repo_path = get_repo_path()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    try:
        from rinalmo.model.downstream import (
            SecStructPredictionHead,
            ncRNAClassificationHead,
            SpliceSitePredictionHead,
            RibosomeLoadingPredictionHead
        )
        from rinalmo.config import model_config as get_model_config
    except ImportError as e:
        raise ImportError(f"Failed to import downstream heads: {e}")

    # Get model config if not provided
    if model_config is None:
        model_config = get_model_config("giga")

    # Map head types to classes
    head_classes = {
        'SecStructPredictionHead': SecStructPredictionHead,
        'ncRNAClassificationHead': ncRNAClassificationHead,
        'SpliceSitePredictionHead': SpliceSitePredictionHead,
        'RibosomeLoadingPredictionHead': RibosomeLoadingPredictionHead
    }

    if head_type not in head_classes:
        raise ValueError(f"Unknown head type: {head_type}. Available: {list(head_classes.keys())}")

    head_class = head_classes[head_type]

    # Create head with config
    embed_dim = model_config.get('embed_dim', 1280)

    if head_type == 'SecStructPredictionHead':
        # SecStructPredictionHead needs num_blocks parameter
        num_blocks = model_config.get('num_blocks', 33)
        head = head_class(embed_dim=embed_dim, num_blocks=num_blocks, **kwargs)

    elif head_type == 'ncRNAClassificationHead':
        # ncRNAClassificationHead needs c_in, embed_dim, n_classes
        c_in = embed_dim
        head_embed_dim = kwargs.get('head_embed_dim', 256)
        n_classes = kwargs.get('n_classes', 5)
        head = head_class(c_in=c_in, embed_dim=head_embed_dim, n_classes=n_classes)

    elif head_type == 'SpliceSitePredictionHead':
        # SpliceSitePredictionHead needs c_in
        c_in = embed_dim
        head = head_class(c_in=c_in, **kwargs)

    elif head_type == 'RibosomeLoadingPredictionHead':
        # RibosomeLoadingPredictionHead needs c_in
        c_in = embed_dim
        head = head_class(c_in=c_in, **kwargs)

    else:
        head = head_class(embed_dim=embed_dim, **kwargs)

    return head


def load_secondary_structure_utils():
    """Lazy load secondary structure utilities."""
    repo_path = get_repo_path()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    try:
        from rinalmo.utils.sec_struct import prob_mat_to_sec_struct, ss_precision, ss_recall, ss_f1
        return prob_mat_to_sec_struct, ss_precision, ss_recall, ss_f1
    except ImportError as e:
        raise ImportError(f"Failed to import secondary structure utils: {e}")


def get_default_model_config() -> dict:
    """Get default RiNALMo model configuration."""
    repo_path = get_repo_path()
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    try:
        from rinalmo.config import model_config
        return model_config("giga")
    except ImportError as e:
        # Fallback minimal config
        return {
            'embed_dim': 1280,
            'num_blocks': 33,
            'alphabet': {
                'standard_tkns': ['A', 'C', 'G', 'T', 'I', 'R', 'Y', 'K', 'M', 'S', 'W', 'B', 'D', 'H', 'V', 'N', '-'],
                'special_tkns': ['<cls>', '<pad>', '<eos>', '<unk>', '<mask>']
            }
        }