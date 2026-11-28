"""Model configuration for OQZHEVI.

`config.py` is implemented in Phase 1 because everything else (tokenizer,
training, evaluation) needs a single source of truth for hyper-parameters.
The Transformer itself arrives in Phase 2.
"""

from oqzhevi.model.config import ModelConfig, TrainingConfig

__all__ = ["ModelConfig", "TrainingConfig"]
