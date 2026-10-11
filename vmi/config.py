from dataclasses import asdict, dataclass, field
import hashlib
import json

ETF = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP"]
STOCKS = ["AAPL", "MSFT", "AMZN", "JPM", "XOM", "JNJ", "PG", "KO", "CAT", "WMT"]
MODEL_NAMES = ["numeric_transformer", "numeric_wide", "lstm", "chart_cnn", "chart_vit",
               "concat", "concat_two_view", "cross_attention", "ensemble", "ieee_adaptation", "vmi"]
ABLATIONS = ["no_alignment", "no_grounding_loss", "no_error_gate", "no_disagreement_gate",
             "no_consistency", "equal_gate", "no_regime", "single_view", "no_reliability", "no_visual_objectives", "shuffled"]

@dataclass
class Config:
    stage: str = "smoke"
    data_source: str = "upload"
    data_path: str = ""
    metadata_path: str = ""
    event_path: str = ""
    output_dir: str = "outputs"
    freeze_path: str = ""
    symbols: list = field(default_factory=lambda: ETF.copy())
    transfer_symbols: list = field(default_factory=lambda: STOCKS.copy())
    lookback: int = 64
    indicator_history: int = 256
    horizon: int = 5
    label_threshold: float = 0.001
    d_model: int = 128
    dropout: float = 0.1
    learning_rate: float = 0.0001
    weight_decay: float = 0.0001
    batch_size: int = 32
    effective_batch_size: int = 128
    epochs: int = 20
    patience: int = 3
    seeds: list = field(default_factory=lambda: [17, 42, 2025])
    models: list = field(default_factory=lambda: MODEL_NAMES + ["xgboost"])
    ablations: list = field(default_factory=lambda: ABLATIONS.copy())
    num_workers: int = 0
    max_samples: int = 0  # zero = all eligible observations; pilots cap only
    bootstrap_repetitions: int = 2000
    bootstrap_block_days: int = 5
    costs_bps: list = field(default_factory=lambda: [1, 5, 10])
    render_styles: list = field(default_factory=lambda: [0, 1])
    def dict(self):
        return asdict(self)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
