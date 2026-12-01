#!/usr/bin/env python3
"""
Dealer gamma levels for NQ and ES, from CBOE option chains.

Self-contained: standard library only, no keys, no arguments.
Writes public/levels.json (NQ), public/es_levels.json (ES), public/status.json

THE WEAK LINK: dealer NET positioning is ESTIMATED, not observed. You know open
interest per strike, not who is long and who is short. This uses the standard
convention (dealers long calls, short puts). When that assumption is wrong the
SIGN inverts, and a gamma flip with the wrong sign says the opposite of the
truth. Set GAMMA_SIGN=inverted to measure how much it is carrying.

Env: GAMMA_OUTDIR GAMMA_WORKDIR GAMMA_BASIS GAMMA_RATE GAMMA_TOP GAMMA_SIGN
"""

import datetime as dt
import json
import math
import os
import sys
import time
import urllib.request
from dataclasses import dataclass

CBOE = "https://cdn.cboe.com/api/global/delayed_quotes/options/{}.json"
SOURCES = {"QQQ": "QQQ", "NDX": "_NDX", "SPX": "_SPX"}
TIMEOUT, RETRIES, MIN_CONTRACTS = 45, 3, 50
SQRT_2PI = math.sqrt(2.0 * math.pi)


@dataclass
class OptionRow:
    strike: float
    T: float
    iv: float
    oi_call: float = 0.0
    oi_put: float = 0.0
    mult: float = 100.0
    src: str = ""


def bs_gamma(S, K, T, sigma, r):
    """Black-Scholes gamma, identical for calls and puts."""
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return 0.0
    try:
        d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    except (ValueError, ZeroDivisionError):
        return 0.0
    return math.exp(-0.5 * d1 * d1) / SQRT_2PI / (S * sigma * math.sqrt(T))


# Standard convention: dealers long calls, short puts. An assumption.
SIGN_STD = {"call": +1.0, "put": -1.0,
            "name": "standard (dealers long calls, short puts)"}
SIGN_INV = {"call": -1.0, "put": +1.0,
            "name": "inverted (dealers short calls, long puts)"}


def gex_at_spot(rows, spot, sg, r):
    """
    Aggregate dealer gamma in dollars per 1% move.
    Gamma is RECOMPUTED at the hypothetical spot; holding it fixed is the
    usual error and it moves the flip a long way.
    """
    total = 0.0
    for o in rows:
        g = bs_gamma(spot, o.strike, o.T, o.iv, r)
        if g == 0.0:
            continue
        total += g * spot * spot * 0.01 * o.mult * (
            sg["call"] * o.oi_call + sg["put"] * o.oi_put)
    return total


def gex_by_strike(rows, spot, sg, r):
    out = {}
    for o in rows:
        g = bs_gamma(spot, o.strike, o.T, o.iv, r)
        if g == 0.0:
            continue
        v = g * spot * spot * 0.01 * o.mult * (
            sg["call"] * o.oi_call + sg["put"] * o.oi_put)
        out[o.strike] = out.get(o.strike, 0.0) + v
    return out


def find_flip(rows, spot, sg, r, lo=0.90, hi=1.10, steps=240):
    """
    Spot where aggregate dealer gamma crosses zero. Scans a grid, then
    bisects the crossing nearest spot. Returns None when gamma does not
    change sign in the window -- a real outcome, not an error.
    """
    a, b = spot * lo, spot * hi
    xs = [a + (b - a) * i / (steps - 1) for i in range(steps)]
    ys = [gex_at_spot(rows, x, sg, r) for x in xs]
    hits = []
    for i in range(len(xs) - 1):
        if ys[i] == 0.0:
            hits.append(xs[i])
        elif ys[i] * ys[i + 1] < 0:
            x0, x1, f0 = xs[i], xs[i + 1], ys[i]
            for _ in range(60):
                m = 0.5 * (x0 + x1)
                fm = gex_at_spot(rows, m, sg, r)
                if f0 * fm <= 0:
                    x1 = m
                else:
                    x0, f0 = m, fm
            hits.append(0.5 * (x0 + x1))
    if not hits:
        return None
    return min(hits, key=lambda c: abs(c - spot))


def parse_symbol(sym):
    """QQQ250117C00500000 -> root, expiry date, C/P, strike."""
    i = 0
    while i < len(sym) and not sym[i].isdigit():
        i += 1
    rest = sym[i:]
    if len(rest) < 15:
        return None
    try:
        return (dt.date(2000 + int(rest[0:2]), int(rest[2:4]), int(rest[4:6])),
                rest[6].upper(), int(rest[7:15]) / 1000.0)
    except ValueError:
        return None


def parse_chain(blob, label):
    data = blob.get("data", blob)
    spot = data.get("current_price") or data.get("close")
    today = dt.date.today()
    rows = {}
    for o in data.get("options", []):
        p = parse_symbol(str(o.get("option", "")))
        if not p:
            continue
        expiry, cp, strike = p
        dte = (expiry - today).days
        if dte <= 0:
            continue
        iv = float(o.get("iv") or 0.0)
        oi = float(o.get("open_interest") or 0.0)
        if iv <= 0 or oi <= 0:
            continue
        key = (strike, expiry)
        row = rows.get(key)
        if row is None:
            row = OptionRow(strike, dte / 365.0, iv, 0.0, 0.0, 100.0, label)
            rows[key] = row
        if cp == "C":
            row.oi_call += oi
        else:
            row.oi_put += oi
        row.iv = max(row.iv, iv)
    return list(rows.values()), (float(spot) if spot else None)


def map_to_nq(rows, ndx_spot, qqq_spot, basis):
    """
    Convert strikes into NQ price space.
    QQQ scales by the LIVE NDX/QQQ ratio, never a hardcoded 41 -- it drifts,
    and it would displace every QQQ-derived level. Multipliers scale with it
    so dollar gamma stays consistent.
    """
    ratio = (ndx_spot / qqq_spot) if (ndx_spot and qqq_spot) else None
    out = []
    for o in rows:
        if o.src == "QQQ":
            if ratio is None:
                continue
            out.append(OptionRow(o.strike * ratio + basis, o.T, o.iv,
                                 o.oi_call, o.oi_put, o.mult * ratio, o.src))
        else:
            out.append(OptionRow(o.strike + basis, o.T, o.iv,
                                 o.oi_call, o.oi_put, o.mult, o.src))
    return out, ratio


def build(rows, spot, sg, top, r):
    by = gex_by_strike(rows, spot, sg, r)
    flip = find_flip(rows, spot, sg, r)
    total = sum(by.values())
    ranked = sorted(by.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "spot": round(spot, 2),
        "total_gex": round(total, 2),
        "regime": "long_gamma" if total > 0 else "short_gamma",
        "gamma_flip": round(flip, 2) if flip is not None else None,
        "sign_assumption": sg["name"],
        "levels": [{"price": round(k, 2), "gex": round(v, 2),
                    "side": "call_wall" if v > 0 else "put_wall",
                    "kind": "gamma_strike"} for k, v in ranked],
    }


def fetch_json(url, tries=RETRIES):
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={
                "Accept": "application/json",
                "User-Agent": "gamma-levels-bot"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e
            if attempt < tries - 1:
                time.sleep(2 ** attempt)
    raise last


def validate(rows, spot, label):
    """Reject a response that parsed but is not usable."""
    if spot is None or not (spot > 0):
        return "%s: no spot price" % label
    if len(rows) < MIN_CONTRACTS:
        return "%s: only %d usable contracts (min %d)" % (label, len(rows), MIN_CONTRACTS)
    ks = [r.strike for r in rows]
    if not (min(ks) < spot < max(ks)):
        return "%s: spot %.2f outside strikes %.2f-%.2f" % (label, spot, min(ks), max(ks))
    if sum(r.oi_call + r.oi_put for r in rows) <= 0:
        return "%s: zero open interest" % label
    return None


def load_source(key, label, workdir):
    blob = fetch_json(CBOE.format(key))
    with open(os.path.join(workdir, label.lower() + ".json"), "w") as f:
        json.dump(blob, f)
    rows, spot = parse_chain(blob, label)
    err = validate(rows, spot, label)
    if err:
        raise ValueError(err)
    return rows, spot


def main():
    outdir = os.environ.get("GAMMA_OUTDIR", ".")
    workdir = os.environ.get("GAMMA_WORKDIR", ".")
    basis = float(os.environ.get("GAMMA_BASIS", "0"))
    rate = float(os.environ.get("GAMMA_RATE", "0.04"))
    top = int(os.environ.get("GAMMA_TOP", "12"))
    sg = SIGN_INV if os.environ.get("GAMMA_SIGN", "").lower().startswith("inv") else SIGN_STD
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(workdir, exist_ok=True)

    loaded, failed = {}, {}
    for label, key in SOURCES.items():
        try:
            rows, spot = load_source(key, label, workdir)
            loaded[label] = (rows, spot)
            print("  %-4s ok    %5d contracts   spot %.2f" % (label, len(rows), spot))
        except Exception as e:
            failed[label] = str(e)
            print("  %-4s FAIL  %s" % (label, e), file=sys.stderr)

    status = {"run_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "sources_ok": sorted(loaded), "sources_failed": failed, "outputs": []}
    written = []

    # NQ needs NDX: it sets the price scale everything maps into.
    if "NDX" in loaded:
        ndx_rows, ndx_spot = loaded["NDX"]
        rows = list(ndx_rows)
        qqq_spot = None
        if "QQQ" in loaded:
            qrows, qqq_spot = loaded["QQQ"]
            rows += qrows
        mapped, ratio = map_to_nq(rows, ndx_spot, qqq_spot, basis)
        doc = build(mapped, ndx_spot + basis, sg, top, rate)
        doc.update({"instrument": "NQ", "basis": basis, "contracts": len(mapped),
                    "ndx_qqq_ratio": round(ratio, 4) if ratio else None,
                    "sources": ["NDX"] + (["QQQ"] if qqq_spot else [])})
        with open(os.path.join(outdir, "levels.json"), "w") as f:
            json.dump(doc, f, indent=2)
        written.append("levels.json")
        status["outputs"].append({"file": "levels.json", "instrument": "NQ",
                                  "gamma_flip": doc["gamma_flip"], "regime": doc["regime"]})
        print("\nNQ  flip=%s  regime=%s  contracts=%d  ratio=%s"
              % (doc["gamma_flip"], doc["regime"], len(mapped), doc["ndx_qqq_ratio"]))
    else:
        print("NDX unavailable -- cannot build NQ levels", file=sys.stderr)

    if "SPX" in loaded:
        srows, sspot = loaded["SPX"]
        shifted = [OptionRow(r.strike + basis, r.T, r.iv, r.oi_call, r.oi_put,
                             r.mult, r.src) for r in srows]
        doc = build(shifted, sspot + basis, sg, top, rate)
        doc.update({"instrument": "ES", "basis": basis,
                    "contracts": len(shifted), "sources": ["SPX"]})
        with open(os.path.join(outdir, "es_levels.json"), "w") as f:
            json.dump(doc, f, indent=2)
        written.append("es_levels.json")
        status["outputs"].append({"file": "es_levels.json", "instrument": "ES",
                                  "gamma_flip": doc["gamma_flip"], "regime": doc["regime"]})
        print("ES  flip=%s  regime=%s  contracts=%d"
              % (doc["gamma_flip"], doc["regime"], len(shifted)))

    with open(os.path.join(outdir, "status.json"), "w") as f:
        json.dump(status, f, indent=2)

    if not written:
        print("\nnothing produced -- every source failed", file=sys.stderr)
        return 1
    print("\nwrote: " + ", ".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
