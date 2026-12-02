#!/usr/bin/env python3
"""
Dealer gamma levels for NQ and ES, built unattended from CBOE option chains.

Self-contained: standard library only, no arguments, no API keys. Written for
GitHub Actions but it runs anywhere python3 does.

WHAT IT DOES
  fetch QQQ, NDX and SPX chains from CBOE
  validate each response on its own
  compute Black-Scholes gamma per strike and aggregate dealer exposure
  solve the gamma flip, the spot where net dealer gamma crosses zero
  write public/levels.json (NQ), public/es_levels.json (ES), public/status.json

THE WEAK LINK -- READ THIS
  Dealer NET positioning is ESTIMATED, not observed. You know open interest per
  strike; you do not know who is long and who is short. This uses the standard
  convention (dealers long calls, short puts). Every published GEX product
  rests on an assumption like it. When the assumption is wrong the SIGN of the
  result inverts, and a gamma flip with the wrong sign tells you precisely the
  opposite of the truth.

  To test how much it is carrying, set GAMMA_SIGN=inverted and compare.

ENVIRONMENT
  GAMMA_OUTDIR   where to write      (default .)
  GAMMA_WORKDIR  scratch for raw     (default .)
  GAMMA_BASIS    NQ future - index   (default 0)
  GAMMA_RATE     risk-free rate      (default 0.04)
  GAMMA_TOP      walls per output    (default 12)
  GAMMA_SIGN     standard|inverted   (default standard)
"""

import datetime as dt
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def bs_gamma(S: float, K: float, T: float, sigma: float, r: float = 0.04) -> float:
    """
    Black-Scholes gamma. Identical for calls and puts.

        gamma = phi(d1) / (S * sigma * sqrt(T))

    Guards: a zero or negative T, sigma or S has no defined gamma. Returning 0
    rather than raising keeps one bad strike in a chain of thousands from
    killing the whole run.
    """
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return 0.0
    try:
        d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    except (ValueError, ZeroDivisionError):
        return 0.0
    return norm_pdf(d1) / (S * sigma * math.sqrt(T))


@dataclass
class OptionRow:
    strike: float          # already converted to NQ price space
    expiry: str            # ISO date
    T: float               # years to expiry
    iv: float
    oi_call: float = 0.0
    oi_put: float = 0.0
    multiplier: float = 100.0
    source: str = ""


class DealerSign:
    """
    Maps open interest to assumed dealer position.

    STANDARD: dealers long calls, short puts. This is the convention behind
    most published GEX numbers. It is an assumption, not a measurement.

    To upgrade, implement a subclass that uses classified option trades and
    pass it in. Nothing else in this file needs to change.
    """

    name = "standard (dealers long calls, short puts)"

    def call_sign(self, row: OptionRow) -> float:
        return +1.0

    def put_sign(self, row: OptionRow) -> float:
        return -1.0


class InvertedSign(DealerSign):
    """The opposite convention, for sensitivity testing. Run both; if your
    conclusion flips, you have learned how much the assumption is carrying."""
    name = "inverted (dealers short calls, long puts)"

    def call_sign(self, row): return -1.0
    def put_sign(self, row):  return +1.0


def gex_at_spot(rows: List[OptionRow], spot: float, sign: DealerSign,
                r: float = 0.04) -> float:
    """
    Aggregate dealer gamma exposure at a hypothetical spot, in dollars per 1%
    move. Gamma is RECOMPUTED at the hypothetical spot -- that is the whole
    point, and skipping it is the most common error in homemade GEX code.
    """
    total = 0.0
    for row in rows:
        g = bs_gamma(spot, row.strike, row.T, row.iv, r)
        if g == 0.0:
            continue
        notional = g * spot * spot * 0.01 * row.multiplier
        total += notional * (sign.call_sign(row) * row.oi_call
                             + sign.put_sign(row) * row.oi_put)
    return total


def gex_by_strike(rows: List[OptionRow], spot: float, sign: DealerSign,
                  r: float = 0.04) -> dict:
    """GEX contributed by each strike, at the CURRENT spot."""
    out = {}
    for row in rows:
        g = bs_gamma(spot, row.strike, row.T, row.iv, r)
        if g == 0.0:
            continue
        notional = g * spot * spot * 0.01 * row.multiplier
        val = notional * (sign.call_sign(row) * row.oi_call
                          + sign.put_sign(row) * row.oi_put)
        out[row.strike] = out.get(row.strike, 0.0) + val
    return out


def find_gamma_flip(rows: List[OptionRow], spot: float, sign: DealerSign,
                    lo_mult: float = 0.90, hi_mult: float = 1.10,
                    steps: int = 240, r: float = 0.04) -> Optional[float]:
    """
    The spot at which aggregate dealer gamma crosses zero.

    Scans a grid and refines the crossing nearest the current spot by
    bisection. Returns None when gamma does not change sign in the window --
    which is a real and common outcome, not an error. Reporting None beats
    inventing a level.
    """
    lo, hi = spot * lo_mult, spot * hi_mult
    xs = [lo + (hi - lo) * i / (steps - 1) for i in range(steps)]
    ys = [gex_at_spot(rows, x, sign, r) for x in xs]

    crossings = []
    for i in range(len(xs) - 1):
        if ys[i] == 0.0:
            crossings.append(xs[i])
        elif ys[i] * ys[i + 1] < 0:
            a, b, fa = xs[i], xs[i + 1], ys[i]
            for _ in range(60):
                m = 0.5 * (a + b)
                fm = gex_at_spot(rows, m, sign, r)
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            crossings.append(0.5 * (a + b))

    if not crossings:
        return None
    return min(crossings, key=lambda c: abs(c - spot))


# ─────────────────────────────────────────────────────────── providers

class CboeFileProvider:
    """
    Parses CBOE delayed-quote JSON already saved to disk.

    Download them yourself (this container's network policy blocks it):
      curl -o qqq.json https://cdn.cboe.com/api/global/delayed_quotes/options/QQQ.json
      curl -o ndx.json https://cdn.cboe.com/api/global/delayed_quotes/options/_NDX.json

    Option symbols look like  QQQ250117C00500000
                              ^^^ root  ^YYMMDD ^C/P ^strike*1000
    """

    def __init__(self, qqq_path=None, ndx_path=None):
        self.qqq_path, self.ndx_path = qqq_path, ndx_path

    @staticmethod
    def _parse_symbol(sym: str):
        i = 0
        while i < len(sym) and not sym[i].isdigit():
            i += 1
        root, rest = sym[:i], sym[i:]
        if len(rest) < 15:
            return None
        yy, mm, dd = int(rest[0:2]), int(rest[2:4]), int(rest[4:6])
        cp = rest[6].upper()
        strike = int(rest[7:15]) / 1000.0
        return root, dt.date(2000 + yy, mm, dd), cp, strike

    def _load(self, path, label):
        with open(path) as f:
            blob = json.load(f)
        data = blob.get("data", blob)
        spot = data.get("current_price") or data.get("close")
        rows = {}
        today = dt.date.today()
        for o in data.get("options", []):
            parsed = self._parse_symbol(o.get("option", ""))
            if not parsed:
                continue
            _root, expiry, cp, strike = parsed
            dte = (expiry - today).days
            if dte <= 0:
                continue                      # expired or expiring today
            iv = float(o.get("iv") or 0.0)
            oi = float(o.get("open_interest") or 0.0)
            if iv <= 0 or oi <= 0:
                continue
            key = (strike, expiry.isoformat())
            row = rows.get(key)
            if row is None:
                row = OptionRow(strike, expiry.isoformat(), dte / 365.0, iv,
                                0.0, 0.0, 100.0, label)
                rows[key] = row
            if cp == "C":
                row.oi_call += oi
            else:
                row.oi_put += oi
            row.iv = max(row.iv, iv) if row.iv else iv
        return list(rows.values()), float(spot) if spot else None

    def fetch(self):
        rows, ndx_spot, qqq_spot = [], None, None
        if self.ndx_path and os.path.exists(self.ndx_path):
            r, ndx_spot = self._load(self.ndx_path, "NDX")
            rows += r
        if self.qqq_path and os.path.exists(self.qqq_path):
            r, qqq_spot = self._load(self.qqq_path, "QQQ")
            rows += r
        if not rows:
            raise SystemExit("no option rows loaded -- check the file paths")
        return rows, ndx_spot, qqq_spot


# ─────────────────────────────────────────────────────────── mapping

def map_to_nq(rows, ndx_spot, qqq_spot, basis=0.0):
    """
    Convert every strike into NQ price space.

    NDX strikes map 1:1 to the index. QQQ strikes are scaled by the live
    NDX/QQQ ratio -- NOT by a hardcoded 41, which drifts and would displace
    every QQQ-derived level.

    `basis` is the NQ future minus the index (carry minus dividends). It
    shifts all levels. Set it from your own screen; it is small but not zero,
    and getting it wrong moves every line by the same amount.
    """
    if not ndx_spot:
        raise SystemExit("need an NDX spot to map into NQ space")
    ratio = (ndx_spot / qqq_spot) if qqq_spot else None
    out = []
    for r in rows:
        if r.source == "QQQ":
            if ratio is None:
                continue
            k = r.strike * ratio
            mult = r.multiplier * ratio   # keep dollar gamma consistent after scaling
        else:
            k, mult = r.strike, r.multiplier
        out.append(OptionRow(k + basis, r.expiry, r.T, r.iv,
                             r.oi_call, r.oi_put, mult, r.source))
    return out, ratio


# ─────────────────────────────────────────────────────────── main

def build(rows, spot, sign, top_n=10, r=0.04):
    by_strike = gex_by_strike(rows, spot, sign, r)
    flip = find_gamma_flip(rows, spot, sign, r=r)
    total = sum(by_strike.values())

    ranked = sorted(by_strike.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    levels = [{
        "price": round(k, 2),
        "gex": round(v, 2),
        "side": "call_wall" if v > 0 else "put_wall",
        "kind": "gamma_strike",
    } for k, v in ranked]

    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "spot": round(spot, 2),
        "total_gex": round(total, 2),
        "regime": "long_gamma" if total > 0 else "short_gamma",
        "gamma_flip": round(flip, 2) if flip is not None else None,
        "sign_assumption": sign.name,
        "levels": levels,
    }




CBOE = "https://cdn.cboe.com/api/global/delayed_quotes/options/{}.json"

# symbol -> (cboe key, label)
SOURCES = {
    "QQQ": ("QQQ",  "QQQ"),
    "NDX": ("_NDX", "NDX"),
    "SPX": ("_SPX", "SPX"),
}

TIMEOUT = 45
RETRIES = 3
MIN_CONTRACTS = 50          # below this the response is not a usable chain


def fetch_json(url, tries=RETRIES):
    """GET with retries and backoff. Returns parsed JSON or raises."""
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={
                "Accept": "application/json",
                "User-Agent": "gamma-levels-bot",
            })
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                if r.status != 200:
                    raise urllib.error.HTTPError(url, r.status, "bad status", r.headers, None)
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:                       # noqa: BLE001 - report, then retry
            last = e
            if attempt < tries - 1:
                time.sleep(2 ** attempt)
    raise last


def validate(rows, spot, label):
    """
    Reject a response that parsed but is not usable. Silently computing gamma
    from a near-empty chain is worse than reporting the source as down.
    """
    if spot is None or not (spot > 0):
        return f"{label}: no spot price"
    if len(rows) < MIN_CONTRACTS:
        return f"{label}: only {len(rows)} usable contracts (min {MIN_CONTRACTS})"
    strikes = [r.strike for r in rows]
    lo, hi = min(strikes), max(strikes)
    if not (lo < spot < hi):
        return f"{label}: spot {spot:.2f} outside strike range {lo:.2f}-{hi:.2f}"
    oi = sum(r.oi_call + r.oi_put for r in rows)
    if oi <= 0:
        return f"{label}: zero total open interest"
    return None


def load_source(key, label, workdir):
    """Fetch one chain, save the raw file, parse and validate it."""
    url = CBOE.format(key)
    raw_path = os.path.join(workdir, f"{label.lower()}.json")
    blob = fetch_json(url)
    with open(raw_path, "w") as f:
        json.dump(blob, f)
    rows, spot = CboeFileProvider()._load(raw_path, label)
    err = validate(rows, spot, label)
    if err:
        raise ValueError(err)
    return rows, spot


def main():
    workdir = os.environ.get("GAMMA_WORKDIR", ".")
    outdir = os.environ.get("GAMMA_OUTDIR", ".")
    basis = float(os.environ.get("GAMMA_BASIS", "0"))
    rate = float(os.environ.get("GAMMA_RATE", "0.04"))
    top = int(os.environ.get("GAMMA_TOP", "12"))
    # Both must exist before anything is written. runner.temp exists on
    # Actions, so this only ever bites a local run -- which is exactly where
    # you want it to work without ceremony.
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(workdir, exist_ok=True)

    loaded, failed = {}, {}
    for label, (key, lab) in SOURCES.items():
        try:
            rows, spot = load_source(key, lab, workdir)
            loaded[label] = (rows, spot)
            print(f"  {label:4s} ok    {len(rows):5d} contracts   spot {spot:,.2f}")
        except Exception as e:                       # noqa: BLE001
            failed[label] = str(e)
            print(f"  {label:4s} FAIL  {e}", file=sys.stderr)

    sign = InvertedSign() if os.environ.get("GAMMA_SIGN","").lower().startswith("inv") else DealerSign()
    written = []
    status = {
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sources_ok": sorted(loaded),
        "sources_failed": failed,
        "outputs": [],
    }

    # ── NQ, from QQQ + NDX. NDX is required: it sets the price scale.
    if "NDX" in loaded:
        ndx_rows, ndx_spot = loaded["NDX"]
        rows = list(ndx_rows)
        qqq_spot = None
        if "QQQ" in loaded:
            qqq_rows, qqq_spot = loaded["QQQ"]
            rows += qqq_rows
        mapped, ratio = map_to_nq(rows, ndx_spot, qqq_spot, basis)
        doc = build(mapped, ndx_spot + basis, sign, top, rate)
        doc.update({
            "instrument": "NQ",
            "ndx_qqq_ratio": round(ratio, 4) if ratio else None,
            "basis": basis,
            "contracts": len(mapped),
            "sources": ["NDX"] + (["QQQ"] if qqq_spot else []),
        })
        path = os.path.join(outdir, "levels.json")
        with open(path, "w") as f:
            json.dump(doc, f, indent=2)
        written.append(path)
        status["outputs"].append({"file": "levels.json", "instrument": "NQ",
                                  "gamma_flip": doc["gamma_flip"],
                                  "regime": doc["regime"]})
        print(f"\nNQ  flip={doc['gamma_flip']}  regime={doc['regime']}  "
              f"contracts={len(mapped)}  ratio={doc['ndx_qqq_ratio']}")
    else:
        print("NDX unavailable -- cannot build NQ levels", file=sys.stderr)

    # ── ES, from SPX. Same maths, no cross-instrument conversion needed.
    if "SPX" in loaded:
        spx_rows, spx_spot = loaded["SPX"]
        shifted = [OptionRow(r.strike + basis, r.expiry, r.T, r.iv,
                             r.oi_call, r.oi_put, r.multiplier, r.source)
                   for r in spx_rows]
        doc = build(shifted, spx_spot + basis, sign, top, rate)
        doc.update({"instrument": "ES", "basis": basis,
                    "contracts": len(shifted), "sources": ["SPX"]})
        path = os.path.join(outdir, "es_levels.json")
        with open(path, "w") as f:
            json.dump(doc, f, indent=2)
        written.append(path)
        status["outputs"].append({"file": "es_levels.json", "instrument": "ES",
                                  "gamma_flip": doc["gamma_flip"],
                                  "regime": doc["regime"]})
        print(f"ES  flip={doc['gamma_flip']}  regime={doc['regime']}  "
              f"contracts={len(shifted)}")

    with open(os.path.join(outdir, "status.json"), "w") as f:
        json.dump(status, f, indent=2)

    if not written:
        # status.json is already on disk above; that file is the signal.
        print("\nnothing produced -- every source failed", file=sys.stderr)
        return 1
    print(f"\nwrote: {', '.join(os.path.basename(w) for w in written)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
