"""Causal finite-support features, NYSE calendar validation, and forward labels."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

OHLC = ["open", "high", "low", "close"]
FEATURES = OHLC + ["volume", "ema20", "ema50", "rsi", "clock_sin", "clock_cos",
                   "volatility", "session_gap", "body", "upper_wick", "lower_wick", "range"]

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def schedule_grid(start, end):
    schedule = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    rows = []
    for session, row in schedule.iterrows():
        ts = pd.date_range(row.market_open, row.market_close, freq="15min", inclusive="left")
        for k, stamp in enumerate(ts):
            rows.append((stamp, str(session.date()), k, len(ts)))
    return pd.DataFrame(rows, columns=["timestamp", "session", "bar_index", "session_bars"])

def validate_bars(frame, metadata, start=None, end=None):
    required = ["symbol", "timestamp"] + OHLC + ["volume"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    for key in ["provider", "feed", "adjustment", "extracted_at", "license", "timestamp_convention", "timeframe"]:
        if not metadata.get(key):
            raise ValueError(f"Provenance requires {key}")
    if metadata["timestamp_convention"] != "bar_start_utc":
        raise ValueError("Supply timezone-aware bar-start timestamps; metadata must say bar_start_utc")
    if metadata["feed"].lower() != "sip":
        raise ValueError("The locked protocol requires SIP; a new feed needs a documented protocol revision")
    if metadata["timeframe"] != "15Min":
        raise ValueError("Metadata must identify 15Min aggregate bars, not subsampled minute data")
    if metadata["adjustment"] not in ["raw", "split"]:
        raise ValueError("Only raw or split-adjusted OHLCV is supported; do not dividend-adjust trade prices")
    strings = frame.timestamp.astype(str)
    if not strings.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
        raise ValueError("Naive timestamps are not accepted")
    frame = frame[required].copy()
    frame.timestamp = pd.to_datetime(frame.timestamp, utc=True)
    frame.symbol = frame.symbol.astype(str).str.upper()
    if frame.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate symbol/timestamp bars")
    values = frame[OHLC + ["volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise ValueError("Nonfinite, nonpositive prices, or negative volume")
    if ((frame.high < frame[OHLC].max(axis=1)) | (frame.low > frame[OHLC].min(axis=1))).any():
        raise ValueError("OHLC ordering violated")
    first = start or frame.timestamp.min().date()
    last = end or frame.timestamp.max().date()
    grid = schedule_grid(first, last)
    grid_times=pd.Index(grid.timestamp)
    off_grid=(~frame.timestamp.isin(grid_times)) & frame.timestamp.dt.floor("15min").isin(grid_times)
    if off_grid.any(): raise ValueError("Off-grid intraday timestamps: expected 15-minute aggregates")
    frame = frame.merge(grid, on="timestamp", how="inner", validate="many_to_one")
    if frame.empty:
        raise ValueError("No regular-session 15-minute bars")
    # The caller records off-session exclusions and missing expected bars.
    return frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True), grid

def load_uploaded(path, metadata_path):
    path = Path(path)
    files = sorted(path.glob("*.parquet")) + sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files or any(not p.exists() for p in files):
        raise FileNotFoundError("Attach CSV/Parquet data and set DATA_PATH")
    frame = pd.concat([pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p) for p in files], ignore_index=True)
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    metadata["input_hashes"] = {p.name: file_hash(p) for p in files}
    return frame, metadata

def alpaca_download(symbols, output_dir, key, secret, license_note):
    """Historical-only API. No account/trading endpoints; credentials never serialized."""
    import requests
    from datetime import datetime, timezone
    if not license_note:
        raise ValueError("Record permission/license terms before downloading")
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    path = folder / "alpaca_sip_15min.csv"
    meta_path = folder / "metadata.json"
    if path.exists() and meta_path.exists():
        return load_uploaded(path, meta_path)
    records = []
    for symbol in symbols:
        for year in range(2018, 2026):
            params = dict(symbols=symbol, timeframe="15Min", start=f"{year}-01-01T00:00:00Z",
                          end=f"{year+1}-01-01T00:00:00Z", feed="sip", adjustment="split",
                          asof="2025-12-31", limit=10000, sort="asc")
            while True:
                response = requests.get("https://data.alpaca.markets/v2/stocks/bars", params=params,
                    headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}, timeout=60)
                if response.status_code != 200:
                    raise RuntimeError(f"Alpaca SIP request failed: HTTP {response.status_code}; no fallback")
                data = response.json()
                for bar in data.get("bars", {}).get(symbol, []):
                    records.append(dict(symbol=symbol, timestamp=bar["t"], open=bar["o"], high=bar["h"],
                                        low=bar["l"], close=bar["c"], volume=bar["v"]))
                token = data.get("next_page_token")
                if not token: break
                params["page_token"] = token
    frame = pd.DataFrame(records)
    if frame.empty: raise ValueError("SIP download returned no observations")
    frame = frame.drop_duplicates(["symbol", "timestamp"]).sort_values(["symbol", "timestamp"])
    frame.to_csv(path, index=False)
    metadata = dict(provider="Alpaca", feed="sip", adjustment="split", license=license_note,
                    timestamp_convention="bar_start_utc", extracted_at=datetime.now(timezone.utc).isoformat(),
                    endpoint="https://data.alpaca.markets/v2/stocks/bars", asof="2025-12-31",timeframe="15Min")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return load_uploaded(path, meta_path)

def finite_ema(values, span, history=256):
    # Finite-support exponentially weighted filter: exact reproducible boundary dependencies.
    decay = 1 - 2 / (span + 1)
    weights = decay ** np.arange(history - 1, -1, -1)
    weights /= weights.sum()
    result = np.full(len(values), np.nan)
    if len(values) >= history:
        result[history-1:] = np.convolve(values, weights[::-1], mode="valid")
    return result

def prepare_partition(bars, symbols, start, end, cfg):
    """Recompute finite-support indicators inside each partition; no inherited EMA state."""
    part = bars[bars.symbol.isin(symbols) & bars.session.between(start, end)].copy()
    groups, manifest = {}, []
    for symbol, raw in part.groupby("symbol", sort=True):
        raw = raw.sort_values("timestamp").reset_index(drop=True)
        expected = schedule_grid(start, end)
        raw = expected.merge(raw.drop(columns=["session", "bar_index", "session_bars"]),
                             on="timestamp", how="left", validate="one_to_one")
        raw["symbol"] = symbol
        # Missing bars break dependency chains; never synthesize prices or contract time.
        raw["segment"] = raw.close.isna().cumsum()
        for _, segment in raw[raw.close.notna()].groupby("segment", sort=False):
            frame = segment.reset_index(drop=True).copy()
            close = frame.close.to_numpy(float)
            frame["ema20"] = finite_ema(close, 20, cfg.indicator_history)
            frame["ema50"] = finite_ema(close, 50, cfg.indicator_history)
            delta = pd.Series(close).diff()
            gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
            loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
            frame["rsi"] = np.where(gain+loss > 0, 100*gain/(gain+loss), 50)
            frame.loc[:13, "rsi"] = np.nan
            frame["volatility"] = np.log(pd.Series(close)).diff().rolling(20, min_periods=20).std()
            local = frame.timestamp.dt.tz_convert("America/New_York")
            minutes = local.dt.hour * 60 + local.dt.minute - 570
            frame["clock_sin"] = np.sin(2*np.pi*minutes/390)
            frame["clock_cos"] = np.cos(2*np.pi*minutes/390)
            frame["session_gap"] = frame.session.ne(frame.session.shift()).astype(float)
            frame["body"] = frame.close-frame.open
            frame["upper_wick"] = frame.high-frame[["open", "close"]].max(axis=1)
            frame["lower_wick"] = frame[["open", "close"]].min(axis=1)-frame.low
            frame["range"] = frame.high-frame.low
            group_id = f"{symbol}:{frame.timestamp.iloc[0].isoformat()}"
            groups[group_id] = frame
            for t in range(cfg.indicator_history + cfg.lookback - 2, len(frame)-cfg.horizon):
                if frame.session.iloc[t] != frame.session.iloc[t+cfg.horizon]: continue
                window = frame.iloc[t-cfg.lookback+1:t+1]
                if not np.isfinite(window[FEATURES].to_numpy(float)).all(): continue
                entry, exit_ = float(frame.open.iloc[t+2]), float(frame.close.iloc[t+5])
                ret = np.log(exit_/entry)
                y = 2 if ret > cfg.label_threshold else 0 if ret < -cfg.label_threshold else 1
                manifest.append(dict(group=group_id, t=t, symbol=symbol, timestamp=frame.timestamp.iloc[t].isoformat(),
                    available_at=(frame.timestamp.iloc[t]+pd.Timedelta(minutes=15)).isoformat(),
                    session=frame.session.iloc[t], bar_index=int(frame.bar_index.iloc[t]), y=y, log_return=ret,
                    entry=entry, exit=exit_, volatility=float(frame.volatility.iloc[t]),
                    feature_start=frame.timestamp.iloc[t-cfg.lookback-cfg.indicator_history+2].isoformat(),
                    label_end=(frame.timestamp.iloc[t+5]+pd.Timedelta(minutes=15)).isoformat()))
    manifest = pd.DataFrame(manifest)
    if manifest.empty: raise ValueError(f"No eligible samples for {start}..{end}: need 319+ contiguous RTH bars")
    if cfg.max_samples:
        if cfg.stage not in ["smoke", "pilot"]: raise ValueError("Sample caps prohibited outside pilots")
        idx = np.linspace(0, len(manifest)-1, min(cfg.max_samples, len(manifest)), dtype=int)
        manifest = manifest.iloc[idx].reset_index(drop=True)
    return groups, manifest

def normalize_window(window):
    values = window[OHLC + ["ema20", "ema50"]].to_numpy(float)
    low, high = values.min(), values.max()
    scale = max(high-low, 1e-8)
    # Price panel uses the same past-window limits, including EMA, with 5% padding.
    floor, scale = low-.05*scale, 1.10*scale
    result = window[FEATURES].to_numpy(dtype=np.float32)
    for col in OHLC + ["ema20", "ema50"]:
        result[:, FEATURES.index(col)] = (window[col].to_numpy()-floor)/scale
    result[:, FEATURES.index("volume")] = np.log1p(window.volume.to_numpy())
    result[:, FEATURES.index("rsi")] /= 100
    for col in ["body", "upper_wick", "lower_wick", "range"]:
        result[:, FEATURES.index(col)] /= scale
    target = result[:, :4].copy()
    # Volume display normalized within the known window; numeric has the same transform.
    vol = result[:, FEATURES.index("volume")]
    result[:, FEATURES.index("volume")] = vol/max(float(vol.max()), 1e-8)
    return result, target

def render_chart(numeric, style=0):
    palettes = [("white", "#177245", "#bf3030", "#2854a1", "#a85e00", "#444444"),
                ("#161b22", "#46c2b4", "#e785ba", "#e2c14b", "#7ebcff", "#e1e6ee"),
                ("#f6f3ea", "#323232", "#888888", "#522e91", "#006b78", "#303030"),
                ("#e8eef3", "#264a73", "#a86520", "#363636", "#8b3092", "#202020")]
    bg, up, down, ema1, ema2, text = palettes[style]
    image = Image.new("RGB", (256, 192), bg); draw = ImageDraw.Draw(image)
    draw.line((0,128,255,128), fill=text); draw.line((0,160,255,160), fill=text)
    price_y = lambda value: int(round(123-np.clip(value, 0, 1)*118))
    for i, row in enumerate(numeric):
        x = 4*i+2; o,h,l,c = row[:4]
        colour = up if c >= o else down
        draw.line((x,price_y(h),x,price_y(l)), fill=colour, width=1 if style != 1 else 2)
        y0,y1 = sorted([price_y(o), price_y(c)])
        draw.rectangle((x-1,y0,x+1,max(y1,y0+1)), fill=colour)
        height = int(round(26*row[FEATURES.index("volume")]))
        draw.rectangle((x-1,157-height,x+1,157), fill=colour)
    for name, colour in [("ema20",ema1),("ema50",ema2)]:
        points = [(4*i+2,price_y(row[FEATURES.index(name)])) for i,row in enumerate(numeric)]
        draw.line(points, fill=colour, width=1 if style != 1 else 2)
    points = [(4*i+2,int(round(188-24*row[FEATURES.index("rsi")]))) for i,row in enumerate(numeric)]
    draw.line(points, fill=text, width=1)
    return np.asarray(image, dtype=np.float32).transpose(2,0,1)/255

class WindowDataset(Dataset):
    def __init__(self, groups, manifest, scaler=None, styles=(0,1), shuffled=False, images=True, hog=False):
        self.groups, self.manifest = groups, manifest.reset_index(drop=True)
        self.scaler, self.styles, self.shuffled, self.images, self.hog = scaler, styles, shuffled, images, hog
        self.pairing=np.arange(len(self.manifest))
        if shuffled:
            # Rotate only among synchronously available samples. No future chart can enter the control.
            for _,indices in self.manifest.groupby("available_at").groups.items():
                indices=np.array(list(indices)); self.pairing[indices]=np.roll(indices,1)
    def __len__(self): return len(self.manifest)
    def raw(self, index):
        row = self.manifest.iloc[index]
        return normalize_window(self.groups[row.group].iloc[int(row.t)-63:int(row.t)+1])
    def __getitem__(self, index):
        numeric,target = self.raw(index)
        visual,_ = self.raw(int(self.pairing[index])) if self.shuffled else (numeric,target)
        scaled = self.scaler.transform(numeric) if self.scaler else numeric
        regime = np.array([numeric[-1,FEATURES.index("volatility")], numeric[-1,FEATURES.index("session_gap")]],np.float32)
        output = dict(numeric=torch.tensor(scaled,dtype=torch.float32), target=torch.tensor(target),
            regime=torch.tensor(regime), y=torch.tensor(int(self.manifest.y.iloc[index])), index=torch.tensor(index))
        if self.images:
            output["images"] = torch.tensor(np.stack([render_chart(visual,s) for s in self.styles]))
        if self.hog:
            from skimage.feature import hog
            gray = render_chart(visual,self.styles[0]).mean(axis=0)
            output["hog"] = torch.tensor(hog(gray,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2)).astype(np.float32))
        return output

def fit_scaler(dataset):
    from sklearn.preprocessing import StandardScaler
    # Each training bar's repeated window membership is intentionally retained.
    scaler = StandardScaler()
    for index in range(len(dataset)):
        numeric,_ = dataset.raw(index)
        scaler.partial_fit(numeric)
    return scaler

def synthetic_bars():
    grid = schedule_grid("2023-01-03","2023-03-31")
    rng=np.random.default_rng(42); frames=[]
    for symbol in ["SPY","QQQ"]:
        close=100*np.exp(np.cumsum(rng.normal(0,.002,len(grid))))
        open_=np.r_[close[0],close[:-1]]
        frames.append(pd.DataFrame(dict(symbol=symbol,timestamp=grid.timestamp,
            open=open_, high=np.maximum(open_,close)*1.002, low=np.minimum(open_,close)*.998,
            close=close,volume=rng.integers(100,10000,len(grid)))))
    metadata=dict(provider="synthetic",feed="sip",adjustment="raw",license="synthetic test fixture only",
        extracted_at="2026-10-11",timestamp_convention="bar_start_utc",timeframe="15Min",synthetic=True)
    return pd.concat(frames,ignore_index=True),metadata
