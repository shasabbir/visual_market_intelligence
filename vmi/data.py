"""Causal finite-support features, NYSE calendar validation, and forward labels."""
from pathlib import Path
import json
import hashlib
import re
import time
from collections import OrderedDict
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

def validate_metadata(metadata):
    if not isinstance(metadata,dict): raise ValueError("Provenance JSON must be an object")
    for key in ["provider", "feed", "adjustment", "extracted_at", "license", "timestamp_convention", "timeframe"]:
        if not metadata.get(key):
            raise ValueError(f"Provenance requires {key}")
    if metadata["timestamp_convention"] != "bar_start_utc":
        raise ValueError("Supply timezone-aware bar-start timestamps; metadata must say bar_start_utc")
    if str(metadata["feed"]).lower() != "sip":
        raise ValueError("The locked protocol requires SIP; a new feed needs a documented protocol revision")
    if metadata["timeframe"] != "15Min":
        raise ValueError("Metadata must identify 15Min aggregate bars, not subsampled minute data")
    if metadata["adjustment"] not in ["raw", "split"]:
        raise ValueError("Only raw or split-adjusted OHLCV is supported; do not dividend-adjust trade prices")


def validate_bars(frame, metadata, start=None, end=None):
    required = ["symbol", "timestamp"] + OHLC + ["volume"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    validate_metadata(metadata)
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

def read_table(path):
    """Preserve binary floats across CSV reloads and subsequent identity checks."""
    options={} if tuple(map(int,pd.__version__.split(".")[:2])) >= (3,1) else {"float_precision":"round_trip"}
    return pd.read_csv(path, **options)


def resolve_upload_files(path):
    if not str(path).strip():
        raise FileNotFoundError("DATA_PATH is empty. Attach real CSV/Parquet bars and select their /kaggle/input/... path")
    path = Path(path)
    files=sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in [".csv",".parquet"]) if path.is_dir() else [path]
    if not files or any(not p.is_file() for p in files):
        raise FileNotFoundError(f"No CSV/Parquet data found at DATA_PATH: {path}")
    if any(p.suffix.lower() not in [".csv",".parquet"] for p in files):
        raise ValueError("DATA_PATH must select a CSV/Parquet file or a directory containing those files")
    return files


def load_uploaded(path, metadata_path):
    files=resolve_upload_files(path)
    if not str(metadata_path).strip() or not Path(metadata_path).is_file():
        raise FileNotFoundError("METADATA_PATH must point to an existing provider/provenance JSON")
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8-sig"))
    validate_metadata(metadata)
    frame = pd.concat([pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p) for p in files], ignore_index=True)
    metadata["input_hashes"] = {p.name: file_hash(p) for p in files}
    return frame, metadata

def alpaca_download(years_by_symbol, output_dir, key, secret, license_note):
    """Download only requested historical SIP slices into atomic, resumable caches.

    ``years_by_symbol`` is explicit so pilot/development cannot accidentally fetch the
    transfer universe or the locked final year. Only the fixed market-data endpoint is
    contacted; credentials are held in memory and never serialized.
    """
    import requests
    from datetime import datetime, timezone
    from .artifacts import atomic_destination, write_json

    if not license_note or not str(license_note).strip():
        raise ValueError("Record permission/license terms before downloading")
    if not key or not secret:
        raise ValueError("Alpaca credentials are empty")
    plan={str(symbol).upper():sorted({int(year) for year in years})
          for symbol,years in years_by_symbol.items()}
    if not plan or any(not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}",symbol) for symbol in plan):
        raise ValueError("Invalid or empty Alpaca symbol plan")
    if any(year < 2018 or year > 2025 for years in plan.values() for year in years):
        raise ValueError("This protocol permits Alpaca years 2018 through 2025 only")

    endpoint="https://data.alpaca.markets/v2/stocks/bars"
    folder=Path(output_dir)/"alpaca_sip_15min"; folder.mkdir(parents=True,exist_ok=True)
    headers={"APCA-API-KEY-ID":key,"APCA-API-SECRET-KEY":secret}
    session=requests.Session()
    frames=[]; hashes={}; downloaded=[]; reused=[]; boundary_exclusions={}
    try:
      for symbol,years in sorted(plan.items()):
        for year in years:
            path=folder/f"{symbol}_{year}.csv"
            created=False
            if path.is_file():
                part=read_table(path)
                reused.append(path.name)
            else:
                created=True
                records=[]
                params=dict(symbols=symbol,timeframe="15Min",start=f"{year}-01-01T00:00:00Z",
                    end=f"{year}-12-31T23:59:59Z",feed="sip",adjustment="split",
                    asof="2025-12-31",limit=10000,sort="asc")
                while True:
                    response=None
                    for attempt in range(5):
                        try:
                            response=session.get(endpoint,params=params,headers=headers,timeout=60,
                                allow_redirects=False)
                        except requests.RequestException as exc:
                            if attempt==4:
                                raise RuntimeError("Alpaca SIP request failed after bounded retries; no fallback") from exc
                            time.sleep(min(2**attempt,8)); continue
                        if response.status_code==200: break
                        if response.status_code==429 or 500<=response.status_code<600:
                            if attempt==4: break
                            retry=response.headers.get("Retry-After","")
                            delay=float(retry) if retry.replace(".","",1).isdigit() else min(2**attempt,8)
                            time.sleep(min(max(delay,0),30)); continue
                        break
                    if response is None or response.status_code!=200:
                        status="no response" if response is None else f"HTTP {response.status_code}"
                        raise RuntimeError(f"Alpaca SIP request failed: {status}; no fallback")
                    try: data=response.json()
                    except ValueError as exc: raise RuntimeError("Alpaca SIP returned invalid JSON") from exc
                    bars=data.get("bars",{}).get(symbol,[])
                    records.extend(dict(symbol=symbol,timestamp=bar["t"],open=bar["o"],high=bar["h"],
                        low=bar["l"],close=bar["c"],volume=bar["v"]) for bar in bars)
                    token=data.get("next_page_token")
                    if not token: break
                    params["page_token"]=token
                part=pd.DataFrame(records)
                if part.empty: raise ValueError(f"Alpaca SIP returned no observations for {symbol} {year}")
                part=part.drop_duplicates(["symbol","timestamp"]).sort_values(["symbol","timestamp"])
                downloaded.append(path.name)
            required={"symbol","timestamp",*OHLC,"volume"}
            if required-set(part.columns):
                raise ValueError(f"Corrupt Alpaca cache part: {path.name}")
            if set(part.symbol.astype(str).str.upper())!={symbol}:
                raise ValueError(f"Alpaca cache symbol mismatch: {path.name}")
            parsed_year=pd.to_datetime(part.timestamp,utc=True,errors="raise").dt.year
            outside=int((parsed_year!=year).sum())
            if outside:
                # Alpaca may return a bar exactly at the exclusive end boundary. Keep
                # the acquisition contract half-open and record every excluded row.
                part=part.loc[parsed_year==year].copy()
                if part.empty: raise ValueError(f"Alpaca returned no in-year observations: {path.name}")
                boundary_exclusions[path.name]=outside
            if created or outside:
                with atomic_destination(path) as temporary: part.to_csv(temporary,index=False)
            frames.append(part); hashes[path.name]=file_hash(path)
    finally:
        session.close()
    frame=pd.concat(frames,ignore_index=True)
    frame=frame.drop_duplicates(["symbol","timestamp"]).sort_values(["symbol","timestamp"]).reset_index(drop=True)
    metadata=dict(provider="Alpaca",feed="sip",adjustment="split",license=str(license_note).strip(),
        timestamp_convention="bar_start_utc",extracted_at=datetime.now(timezone.utc).isoformat(),
        endpoint=endpoint,asof="2025-12-31",timeframe="15Min",requested_years=plan,
        input_hashes=hashes,cache_downloaded=downloaded,cache_reused=reused,
        half_open_boundary_rows_excluded=boundary_exclusions)
    write_json(folder/"last_request_metadata.json",metadata)
    return frame,metadata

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
            issues=np.arange(cfg.indicator_history+cfg.lookback-2,len(frame)-cfg.horizon)
            if not len(issues): continue
            finite=np.isfinite(frame[FEATURES].to_numpy(float)).all(axis=1)
            cumulative=np.r_[0,np.cumsum(finite)]
            sessions=frame.session.to_numpy()
            eligible=((cumulative[issues+1]-cumulative[issues-cfg.lookback+1])==cfg.lookback)&(sessions[issues]==sessions[issues+cfg.horizon])
            issues=issues[eligible]
            if not len(issues): continue
            entry=frame.open.to_numpy()[issues+2]; exit_=frame.close.to_numpy()[issues+5]
            returns=np.log(exit_/entry)
            stamps=np.array([stamp.isoformat() for stamp in frame.timestamp])
            ends=np.array([(stamp+pd.Timedelta(minutes=15)).isoformat() for stamp in frame.timestamp])
            manifest.append(pd.DataFrame(dict(group=group_id,t=issues,symbol=symbol,timestamp=stamps[issues],
                available_at=ends[issues],session=sessions[issues],bar_index=frame.bar_index.to_numpy()[issues].astype(int),
                y=np.where(returns>cfg.label_threshold,2,np.where(returns < -cfg.label_threshold,0,1)),
                log_return=returns,entry=entry,exit=exit_,volatility=frame.volatility.to_numpy()[issues],
                feature_start=stamps[issues-cfg.lookback-cfg.indicator_history+2],label_end=ends[issues+5])))
    manifest = pd.concat(manifest,ignore_index=True) if manifest else pd.DataFrame()
    if manifest.empty: raise ValueError(f"No eligible samples for {start}..{end}: need 319+ contiguous RTH bars")
    if cfg.max_samples:
        if cfg.stage not in ["smoke", "pilot"]: raise ValueError("Sample caps prohibited outside pilots")
        # Preserve synchronous cross-asset pairs for the shuffled pilot control.
        groups_by_time=list(manifest.groupby("available_at",sort=True).groups.values())
        width=max(len(indices) for indices in groups_by_time)
        candidates=[list(indices) for indices in groups_by_time if len(indices)==width]
        count=min(len(candidates),max(1,int(np.ceil(cfg.max_samples/width))))
        selected=np.linspace(0,len(candidates)-1,count,dtype=int)
        idx=sorted(index for i in selected for index in candidates[i])[:cfg.max_samples]
        manifest = manifest.loc[idx].reset_index(drop=True)
    return groups, manifest

def normalize_values(window):
    """Array equivalent of the original window transform; no pandas per sample."""
    values = window[:, [0,1,2,3,5,6]]
    low, high = values.min(), values.max()
    scale = max(high-low, 1e-8)
    # Price panel uses the same past-window limits, including EMA, with 5% padding.
    floor, scale = low-.05*scale, 1.10*scale
    result = window.astype(np.float32,copy=True)
    for col in OHLC + ["ema20", "ema50"]:
        index=FEATURES.index(col)
        result[:,index] = (window[:,index]-floor)/scale
    result[:, FEATURES.index("volume")] = np.log1p(window[:,FEATURES.index("volume")])
    result[:, FEATURES.index("rsi")] /= 100
    for col in ["body", "upper_wick", "lower_wick", "range"]:
        result[:, FEATURES.index(col)] /= scale
    target = result[:, :4].copy()
    # Volume display normalized within the known window; numeric has the same transform.
    vol = result[:, FEATURES.index("volume")]
    result[:, FEATURES.index("volume")] = vol/max(float(vol.max()), 1e-8)
    return result, target


def normalize_window(window):
    return normalize_values(window[FEATURES].to_numpy(float))

PALETTES = [("white", "#177245", "#bf3030", "#2854a1", "#a85e00", "#444444"),
                ("#161b22", "#46c2b4", "#e785ba", "#e2c14b", "#7ebcff", "#e1e6ee"),
                ("#f6f3ea", "#323232", "#888888", "#522e91", "#006b78", "#303030"),
                ("#e8eef3", "#264a73", "#a86520", "#363636", "#8b3092", "#202020")]

def render_chart(numeric, style=0, indexed=False):
    bg, up, down, ema1, ema2, text = range(6) if indexed else PALETTES[style]
    image = Image.new("L" if indexed else "RGB", (256, 192), bg); draw = ImageDraw.Draw(image)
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
    if indexed:
        return np.asarray(image, dtype=np.uint8)
    return np.asarray(image, dtype=np.float32).transpose(2,0,1)/255

class WindowDataset(Dataset):
    def __init__(self, groups, manifest, scaler=None, styles=(0,1), shuffled=False, images=True, hog=False,cache_samples=64):
        self.groups, self.manifest = groups, manifest.reset_index(drop=True)
        self.scaler, self.styles, self.shuffled, self.images, self.hog = scaler, styles, shuffled, images, hog
        self._arrays={name:frame[FEATURES].to_numpy(float,copy=True) for name,frame in groups.items()}
        self._references=list(zip(self.manifest.group,self.manifest.t.astype(int)))
        self._labels=self.manifest.y.to_numpy(dtype=np.int64)
        h=hashlib.sha256()
        for name,values in sorted(self._arrays.items()):
            h.update(name.encode()); h.update(values.tobytes())
            values.flags.writeable=False
        self.feature_hash=h.hexdigest()
        self.cache_samples=max(0,int(cache_samples)); self._render_cache=OrderedDict()
        self.pairing=np.arange(len(self.manifest))
        if shuffled:
            # Rotate only among synchronously available samples. No future chart can enter the control.
            for _,indices in self.manifest.groupby("available_at").groups.items():
                indices=np.array(list(indices)); self.pairing[indices]=np.roll(indices,1)
    def __len__(self): return len(self.manifest)
    def raw(self, index):
        group,t=self._references[index]
        return normalize_values(self._arrays[group][t-63:t+1])
    def __getitem__(self, index):
        numeric,target = self.raw(index)
        visual,_ = self.raw(int(self.pairing[index])) if self.shuffled else (numeric,target)
        scaled = self.scaler.transform(numeric) if self.scaler else numeric
        regime = np.array([numeric[-1,FEATURES.index("volatility")], numeric[-1,FEATURES.index("session_gap")]],np.float32)
        output = dict(numeric=torch.tensor(scaled,dtype=torch.float32), target=torch.tensor(target),
            regime=torch.tensor(regime), y=torch.tensor(int(self._labels[index])), index=torch.tensor(index))
        if self.images:
            key=int(self.pairing[index]); cached=self._render_cache.pop(key,None)
            if cached is None:
                cached=np.rint(np.stack([render_chart(visual,s) for s in self.styles])*255).astype(np.uint8)
            if self.cache_samples:
                self._render_cache[key]=cached
                if len(self._render_cache)>self.cache_samples: self._render_cache.popitem(last=False)
            output["images"] = torch.from_numpy(cached.astype(np.float32)/255)
        if self.hog:
            from skimage.feature import hog
            gray = render_chart(visual,self.styles[0]).mean(axis=0)
            output["hog"] = torch.tensor(hog(gray,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2)).astype(np.float32))
        return output

def fit_scaler(dataset,chunk_size=1024):
    from sklearn.preprocessing import StandardScaler
    # Each training bar's repeated window membership is intentionally retained.
    scaler = StandardScaler()
    for start in range(0,len(dataset),chunk_size):
        scaler.partial_fit(np.concatenate([dataset.raw(i)[0] for i in range(start,min(start+chunk_size,len(dataset)))],axis=0))
    return scaler

def synthetic_bars(start="2023-01-03",end="2023-03-31",seed=42,symbols=("SPY","QQQ")):
    grid = schedule_grid(start,end)
    rng=np.random.default_rng(seed); frames=[]
    for symbol in symbols:
        close=100*np.exp(np.cumsum(rng.normal(0,.002,len(grid))))
        open_=np.r_[close[0],close[:-1]]
        frames.append(pd.DataFrame(dict(symbol=symbol,timestamp=grid.timestamp,
            open=open_, high=np.maximum(open_,close)*1.002, low=np.minimum(open_,close)*.998,
            close=close,volume=rng.integers(100,10000,len(grid)))))
    metadata=dict(provider="synthetic",feed="sip",adjustment="raw",license="synthetic test fixture only",
        extracted_at="2026-10-11",timestamp_convention="bar_start_utc",timeframe="15Min",synthetic=True)
    return pd.concat(frames,ignore_index=True),metadata
