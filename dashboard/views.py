import json
import uuid
from pathlib import Path
from time import sleep

import numpy as np
import torch
import torch.nn as nn
from django.conf import settings
from django.http import JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Jena Climate helpers
# ---------------------------------------------------------------------------

JENA_CSV_CANDIDATES = [
    Path(settings.BASE_DIR) / "jena_climate_2009_2016.csv",
    Path(settings.BASE_DIR) / "data" / "jena_climate_2009_2016.csv",
    Path(settings.BASE_DIR) / "dashboard" / "jena_climate_2009_2016.csv",
]


def _synthetic_jena(length: int = 80000, seed: int = 42) -> np.ndarray:
    """Fallback when CSV not present: seasonal + trend + noise mimicking T (degC)."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32)
    # yearly seasonality (365.25*144 = 52596 per year at 10-min intervals, but we compress)
    yearly = 10 * np.sin(2 * np.pi * t / 5256)  # ~36.5 days per cycle compressed for demo
    daily = 3 * np.sin(2 * np.pi * t / 144)  # diurnal
    trend = 0.00002 * t
    noise = rng.normal(0, 1.2, size=length).astype(np.float32)
    base = 8 + yearly + daily + trend + noise
    # clip to realistic Jena range
    return np.clip(base, -15, 35).astype(np.float32)


def _load_jena_series(train_size_hint: int = 20000) -> np.ndarray:
    # try real CSV
    for p in JENA_CSV_CANDIDATES:
        if p.exists():
            try:
                import pandas as pd  # lazy

                df = pd.read_csv(p)
                # try common column names
                for col in ["T (degC)", "T_degC", "temperature", "temp", "T"]:
                    if col in df.columns:
                        arr = df[col].values.astype(np.float32)
                        # drop NaNs
                        arr = arr[~np.isnan(arr)]
                        if len(arr) > 1000:
                            return arr
                # fallback: second numeric column
                nums = df.select_dtypes(include=[np.number])
                if nums.shape[1] >= 1:
                    arr = nums.iloc[:, 0].values.astype(np.float32)
                    arr = arr[~np.isnan(arr)]
                    if len(arr) > 1000:
                        return arr
            except Exception:
                continue
    # synthetic
    # choose length ~ 80k (much smaller than 420k but enough for demo speed)
    # if train_size_hint large, extend
    synth_len = max(80000, train_size_hint + 50000)
    synth_len = min(synth_len, 250000)
    return _synthetic_jena(length=synth_len)


class TimeSeriesDataset(Dataset):
    def __init__(self, data: np.ndarray | torch.Tensor, lookback: int):
        if isinstance(data, np.ndarray):
            self.data = torch.FloatTensor(data)
        else:
            self.data = data.float()
        self.lookback = int(lookback)

    def __len__(self):
        return max(0, len(self.data) - self.lookback)

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.lookback]
        y = self.data[idx + self.lookback]
        return x, y


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class RNNModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1, output_size=1):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


class GRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=1, output_size=1):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


def _build_model(model_type: str, hidden_size: int, num_layers: int) -> nn.Module:
    mt = (model_type or "lstm").lower()
    if mt == "rnn":
        return RNNModel(input_size=1, hidden_size=hidden_size, num_layers=num_layers)
    if mt == "gru":
        return GRUModel(input_size=1, hidden_size=hidden_size, num_layers=num_layers)
    return LSTMModel(input_size=1, hidden_size=hidden_size, num_layers=num_layers)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def home(request):
    return render(request, "dashboard/home.html")


def training(request):
    return render(request, "dashboard/training.html")


def predict_page(request):
    return render(request, "dashboard/predict.html")


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------


def _resolve_path(file_path: str) -> Path:
    p = Path(file_path)
    if p.is_absolute():
        return p
    cand = Path(settings.BASE_DIR) / p
    if cand.exists():
        return cand
    return p


def _load_payload(file_path: str) -> dict:
    p = _resolve_path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"model file not found: {p}")
    payload = torch.load(p, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload
    # raw state_dict
    if isinstance(payload, dict) and any(k.endswith("weight") for k in payload.keys()):
        return {"state_dict": payload, "meta": {}, "scaler": {}}
    raise ValueError("unsupported .pt format")


# ---------------------------------------------------------------------------
# SSE training
# ---------------------------------------------------------------------------


@csrf_exempt
def train(request):
    """SSE endpoint. POST JSON or GET query params.

    Expected JSON:
      {model_type: rnn|lstm|gru, lookback, hidden_size, num_layers, epochs, lr, batch_size, train_size, stride}

    Streams: data: {"epoch":..., "train_loss":..., "val_loss":..., "mae":...}\n\n
    Final frame includes {"type":"done","model_id":..., "file_path":...}
    """
    # ---- parse params (POST JSON preferred) ----
    defaults = dict(model_type="lstm", lookback=60, hidden_size=64, num_layers=2, epochs=20, lr=0.001, batch_size=256, train_size=20000)
    params = dict(defaults)

    try:
        if request.method == "POST" and request.body:
            body = json.loads(request.body.decode() or "{}")
            for k in params:
                if k in body and body[k] is not None:
                    params[k] = body[k]
            # alias
            if "model" in body and "model_type" not in body:
                params["model_type"] = body["model"]
            if "hidden" in body:
                params["hidden_size"] = body["hidden"]
            if "layers" in body:
                params["num_layers"] = body["layers"]
        elif request.method == "GET":
            for k in params:
                v = request.GET.get(k)
                if v is not None:
                    try:
                        # try int then float
                        if k in ("model_type",):
                            params[k] = v
                        elif k in ("lr",):
                            params[k] = float(v)
                        else:
                            params[k] = int(v)
                    except Exception:
                        params[k] = v
    except Exception:
        pass

    # clamp / sanitize
    model_type = str(params.get("model_type", "lstm")).lower()
    if model_type not in ("rnn", "lstm", "gru"):
        model_type = "lstm"
    lookback = max(5, min(240, int(params.get("lookback", 60))))
    hidden_size = max(4, min(256, int(params.get("hidden_size", 64))))
    num_layers = max(1, min(4, int(params.get("num_layers", 2))))
    epochs = max(1, min(100, int(params.get("epochs", 20))))
    lr = float(params.get("lr", 0.001))
    lr = max(1e-5, min(0.1, lr))
    batch_size = max(16, min(1024, int(params.get("batch_size", 256))))
    train_size = max(1000, min(400000, int(params.get("train_size", 20000))))

    def event_stream():
        nonlocal model_type, lookback, hidden_size, num_layers, epochs, lr, batch_size, train_size
        try:
            # Load Jena series
            series = _load_jena_series(train_size_hint=train_size + lookback + 2000)
            n = len(series)
            if train_size + lookback + 1000 > n:
                train_size = max(1000, n - lookback - 2000)

            # Split chronologically, fit scaler on train only
            raw_train = series[:train_size]
            scaler = MinMaxScaler()
            scaler.fit(raw_train.reshape(-1, 1))
            scaled = scaler.transform(series.reshape(-1, 1)).flatten().astype(np.float32)

            train_data = scaled[:train_size]
            # keep overlap for windowing into test
            test_data = scaled[train_size - lookback :]

            train_ds = TimeSeriesDataset(train_data, lookback)
            test_ds = TimeSeriesDataset(test_data, lookback)
            if len(train_ds) == 0 or len(test_ds) == 0:
                yield f"data: {json.dumps({'error': 'not enough data for lookback'})}\n\n"
                return

            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

            model = _build_model(model_type, hidden_size, num_layers)
            criterion = nn.MSELoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

            last_train = None
            last_val = None
            last_mae = None

            for epoch in range(epochs):
                model.train()
                train_loss_sum = 0.0
                for X_b, y_b in train_loader:
                    X_b = X_b.unsqueeze(-1)  # (B, T, 1)
                    y_b = y_b.unsqueeze(-1)
                    pred = model(X_b)
                    loss = criterion(pred, y_b)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    train_loss_sum += float(loss.item())
                train_loss = train_loss_sum / max(1, len(train_loader))

                # val
                model.eval()
                val_sum = 0.0
                with torch.no_grad():
                    for X_b, y_b in test_loader:
                        X_b = X_b.unsqueeze(-1)
                        y_b = y_b.unsqueeze(-1)
                        pred = model(X_b)
                        val_sum += float(criterion(pred, y_b.unsqueeze(-1) if y_b.dim() == 1 else y_b).item()) if False else float(criterion(pred, y_b).item())
                val_loss = val_sum / max(1, len(test_loader))
                last_train, last_val = train_loss, val_loss

                # optional MAE on small sample for live feel
                mae = None
                try:
                    with torch.no_grad():
                        # sample 2000 points from test
                        sample_n = min(2000, len(test_ds))
                        if sample_n > 0:
                            idx = np.linspace(0, len(test_ds) - 1, sample_n, dtype=int)
                            X_s = torch.stack([test_ds[i][0] for i in idx]).unsqueeze(-1)
                            y_s = torch.tensor([float(test_ds[i][1]) for i in idx]).unsqueeze(-1)
                            pred_s = model(X_s)
                            # denormalize
                            pred_den = scaler.inverse_transform(pred_s.detach().cpu().numpy())
                            y_den = scaler.inverse_transform(y_s.detach().cpu().numpy())
                            mae = float(np.mean(np.abs(pred_den - y_den)))
                            last_mae = mae
                except Exception:
                    mae = last_mae

                payload = dict(epoch=epoch, train_loss=round(train_loss, 6), val_loss=round(val_loss, 6))
                if mae is not None:
                    payload["mae"] = round(mae, 4)
                # also send preview of last 50 preds vs actual for chart
                try:
                    if epoch % 1 == 0 or epoch == epochs - 1:
                        with torch.no_grad():
                            take = min(120, len(test_ds))
                            if take > 0:
                                X_take = torch.stack([test_ds[i][0] for i in range(take)]).unsqueeze(-1)
                                y_take = np.array([float(test_ds[i][1]) for i in range(take)], dtype=np.float32)
                                pred_take = model(X_take).squeeze().detach().cpu().numpy()
                                # denormalize first 60 for preview
                                pred_den = scaler.inverse_transform(pred_take.reshape(-1, 1)).flatten()
                                actual_den = scaler.inverse_transform(y_take.reshape(-1, 1)).flatten()
                                payload["pred_preview"] = [round(float(v), 3) for v in pred_den[:60]]
                                payload["actual_preview"] = [round(float(v), 3) for v in actual_den[:60]]
                except Exception:
                    pass

                yield f"data: {json.dumps(payload)}\n\n"
                sleep(0.02)

            # persist
            save_dir = Path(settings.BASE_DIR) / "saved_models"
            save_dir.mkdir(parents=True, exist_ok=True)
            fname = f"ts_{model_type}_{timezone.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.pt"
            fpath = save_dir / fname
            # scaler params
            scaler_dict = dict(min=float(scaler.data_min_[0]), max=float(scaler.data_max_[0]), scale=float(scaler.scale_[0]), min_=float(scaler.min_[0]))
            # full meta
            meta = dict(
                model_type=model_type,
                lookback=lookback,
                hidden_size=hidden_size,
                num_layers=num_layers,
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                train_size=train_size,
                train_loss=last_train,
                val_loss=last_val,
                mae=last_mae,
                arch=f"{model_type.upper()}({hidden_size},{num_layers})->Linear",
            )
            torch.save(dict(state_dict=model.state_dict(), meta=meta, scaler=scaler_dict), fpath)
            try:
                rel = str(fpath.relative_to(settings.BASE_DIR))
            except ValueError:
                rel = str(fpath)

            from dashboard.models import TimeseriesModel

            obj = TimeseriesModel.objects.create(
                model_type=model_type,
                lookback=lookback,
                hidden_size=hidden_size,
                num_layers=num_layers,
                epochs=epochs,
                learning_rate=lr,
                batch_size=batch_size,
                train_size=train_size,
                file_path=rel,
                train_loss=last_train,
                val_loss=last_val,
                mae=last_mae,
            )
            yield f"data: {json.dumps(dict(type='done', model_id=obj.id, file_path=rel, meta=meta))}\n\n"

        except Exception as e:
            yield f"data: {json.dumps(dict(error=str(e)))}" + "\n\n"

    resp = StreamingHttpResponse(event_stream(), content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    resp["X-Accel-Buffering"] = "no"
    return resp


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@csrf_exempt
@require_http_methods(["GET"])
def model_list(request):
    from dashboard.models import TimeseriesModel

    qs = TimeseriesModel.objects.order_by("-create_on")
    data = []
    for m in qs:
        item = dict(
            id=m.id,
            model_type=m.model_type,
            lookback=m.lookback,
            hidden_size=m.hidden_size,
            num_layers=m.num_layers,
            epochs=m.epochs,
            learning_rate=m.learning_rate,
            batch_size=m.batch_size,
            train_size=m.train_size,
            file_path=m.file_path,
            train_loss=m.train_loss,
            val_loss=m.val_loss,
            mae=m.mae,
            create_on=m.create_on.isoformat() if m.create_on else None,
            update_on=m.update_on.isoformat() if m.update_on else None,
        )
        # enrich with payload meta if available
        try:
            if m.file_path:
                p = _load_payload(m.file_path)
                item["meta"] = p.get("meta", {})
                item["scaler"] = p.get("scaler", {})
        except Exception:
            pass
        data.append(item)
    return JsonResponse(data, safe=False)


@csrf_exempt
@require_http_methods(["GET"])
def model_detail(request, pk: int):
    from dashboard.models import TimeseriesModel

    try:
        m = TimeseriesModel.objects.get(pk=pk)
    except TimeseriesModel.DoesNotExist:
        return JsonResponse({"error": "not found"}, status=404)
    try:
        payload = _load_payload(m.file_path)
    except Exception as e:
        return JsonResponse({"error": f"load failed: {e}", "file_path": m.file_path}, status=500)
    sd = payload.get("state_dict", {})
    # expose weight shapes for inspection
    shapes = {k: list(v.shape) if hasattr(v, "shape") else None for k, v in sd.items()}
    return JsonResponse(
        dict(
            id=m.id,
            model_type=m.model_type,
            lookback=m.lookback,
            hidden_size=m.hidden_size,
            num_layers=m.num_layers,
            epochs=m.epochs,
            learning_rate=m.learning_rate,
            batch_size=m.batch_size,
            train_size=m.train_size,
            file_path=m.file_path,
            train_loss=m.train_loss,
            val_loss=m.val_loss,
            mae=m.mae,
            create_on=m.create_on.isoformat() if m.create_on else None,
            update_on=m.update_on.isoformat() if m.update_on else None,
            meta=payload.get("meta", {}),
            scaler=payload.get("scaler", {}),
            shapes=shapes,
        )
    )


@csrf_exempt
@require_http_methods(["POST"])
def predict(request):
    """Predict with saved model.

    Body: {model_id, lookback_window: [float], steps: int (for multi-step)}
    If lookback_window not given, uses recent synthetic Jena window.
    """
    try:
        body = json.loads(request.body.decode() or "{}")
    except Exception:
        return JsonResponse({"error": "invalid json"}, status=400)

    pk = body.get("model_id") or body.get("id") or body.get("pk")
    if pk is None:
        return JsonResponse({"error": "model_id required"}, status=400)
    try:
        pk = int(pk)
    except Exception:
        return JsonResponse({"error": "model_id must be int"}, status=400)

    from dashboard.models import TimeseriesModel

    try:
        m = TimeseriesModel.objects.get(pk=pk)
    except TimeseriesModel.DoesNotExist:
        return JsonResponse({"error": "model not found"}, status=404)

    try:
        payload = _load_payload(m.file_path)
    except Exception as e:
        return JsonResponse({"error": f"load failed: {e}"}, status=500)

    meta = payload.get("meta", {})
    scaler_d = payload.get("scaler", {})
    state_dict = payload["state_dict"]
    lookback = int(meta.get("lookback", m.lookback))
    model_type = meta.get("model_type", m.model_type)
    hidden_size = int(meta.get("hidden_size", m.hidden_size))
    num_layers = int(meta.get("num_layers", m.num_layers))

    # Build scaler inverse helper
    def _scale(arr: np.ndarray) -> np.ndarray:
        if not scaler_d:
            return arr
        # MinMax: scaled = (x - min) * scale + min_
        # Actually sklearn: scale = 1/(max-min), min_ = -min*scale
        scl = float(scaler_d.get("scale", 1.0))
        mn = float(scaler_d.get("min_", 0.0))
        return arr * scl + mn

    def _inv_scale(arr: np.ndarray) -> np.ndarray:
        if not scaler_d:
            return arr
        scl = float(scaler_d.get("scale", 1.0))
        mn = float(scaler_d.get("min_", 0.0))
        # inverse: x = (scaled - min_) / scale
        return (arr - mn) / scl

    # parse input window
    window = body.get("window") or body.get("lookback_window") or body.get("x") or body.get("series")
    steps = int(body.get("steps", 1))
    steps = max(1, min(200, steps))

    if window is not None:
        try:
            if isinstance(window, list) and len(window) > 0 and isinstance(window[0], dict):
                # [{t:..., v:...}]
                window_vals = [float(p.get("v", p.get("value", p.get("y", 0)))) for p in window]
            else:
                window_vals = [float(v) for v in window]
        except Exception as e:
            return JsonResponse({"error": f"window parse failed: {e}"}, status=400)
        if len(window_vals) != lookback:
            return JsonResponse({"error": f"window length must be {lookback}, got {len(window_vals)}"}, status=400)
    else:
        # use recent synthetic window
        series = _load_jena_series(train_size_hint=m.train_size)
        # denormalized recent window
        window_vals = series[-(lookback + steps) : -steps].tolist() if len(series) >= lookback + steps else series[-lookback:].tolist()
        if len(window_vals) < lookback:
            window_vals = (_synthetic_jena(lookback).tolist())

    # scale window
    window_arr = np.array(window_vals, dtype=np.float32)
    # need scaler: fit from payload scaler; transform via same formula
    # scaled = (x - data_min) * scale + min_  but easier: use scaler transform if we reconstruct scaler
    try:
        if scaler_d:
            # reconstruct scaler inverse properly: use stored min/max/scale/min_
            # transform: scaled = (x - min) * scale + min_ ? Actually sklearn MinMax: X_scaled = X * scale + min_
            # where scale = 1/(max-min), min_ = -data_min*scale. So X_scaled = (X - data_min)/(data_max-data_min)
            # We'll compute scaled = (window - data_min) * scale
            dmin = float(scaler_d.get("min", 0))
            dmax = float(scaler_d.get("max", 1))
            rng = dmax - dmin if dmax != dmin else 1.0
            scaled_window = (window_arr - dmin) / rng
            scaled_window = np.clip(scaled_window, 0, 1)
        else:
            scaled_window = window_arr
    except Exception:
        scaled_window = window_arr

    # build model
    model = _build_model(model_type, hidden_size, num_layers)
    try:
        model.load_state_dict(state_dict)
    except Exception as e:
        return JsonResponse({"error": f"load_state_dict failed: {e}"}, status=500)
    model.eval()

    preds_scaled = []
    current = torch.FloatTensor(scaled_window)  # (T,)
    with torch.no_grad():
        for _ in range(steps):
            inp = current.unsqueeze(0).unsqueeze(-1)  # (1, T, 1)
            out = model(inp)  # (1,1)
            nxt = float(out.squeeze().item())
            preds_scaled.append(nxt)
            # slide window for multi-step
            current = torch.cat([current[1:], torch.tensor([nxt])])

    preds = _inv_scale(np.array(preds_scaled, dtype=np.float32)).tolist()
    preds = [round(float(v), 4) for v in preds]

    # also compute metrics if true future given
    true_vals = body.get("true") or body.get("y_true") or body.get("actual")
    mae = None
    if true_vals and isinstance(true_vals, list) and len(true_vals) == steps:
        try:
            true_f = [float(v) for v in true_vals]
            mae = float(np.mean(np.abs(np.array(true_f) - np.array(preds))))
        except Exception:
            pass

    resp = dict(model_id=m.id, model_type=model_type, lookback=lookback, steps=steps, window=[round(float(v), 3) for v in window_vals], pred=preds)
    if mae is not None:
        resp["mae"] = round(mae, 4)
    resp["meta"] = meta
    return JsonResponse(resp)


@csrf_exempt
@require_http_methods(["GET"])
def jena_preview(request):
    """Return a slice of (synthetic or real) Jena series for charting."""
    try:
        n = int(request.GET.get("n", 500))
    except Exception:
        n = 500
    n = max(50, min(5000, n))
    offset = int(request.GET.get("offset", 0))
    series = _load_jena_series()
    offset = max(0, min(len(series) - n - 1, offset))
    slice_arr = series[offset : offset + n]
    # also return timestamps synthetic
    return JsonResponse(dict(offset=offset, total=len(series), values=[round(float(v), 3) for v in slice_arr], columns=["T (degC)"]))
