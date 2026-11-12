"""Numba kernels of fastbt: the dual-MA cross strategy and its execution engine as one compiled loop.

Everything here works on plain numpy arrays (no DataFrames).  The arithmetic is a line-by-line port of the
original pandas path (``strategies/DualMACross.py`` + ``alib/execution_engine_lookinsidebar.py``), with the same
operation order and no fast-math, so results are bit-identical to it.

The speed comes from two things:

* **no DataFrames in the hot path** - indicators are the same Kahan rolling mean pandas uses, but called on bare arrays;
* **a sparse, event-driven loop** - the strategy only changes state on cross bars, fills and bars that touch a bracket
  level, so the simulation jumps over every idle bar instead of walking all of them.

``NUMBA_DISABLE_JIT=1`` runs the very same functions as plain (slow) Python, which is handy for debugging.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

_JIT = dict(cache=True, nogil=True)

# output columns of run_batch
COL_FILLS, COL_POSITION, COL_EQUITY, COL_AMBIGUOUS, COL_RESOLVED, COL_DIGEST, COL_SHARPE, COL_MAXDD = range(8)
N_OUT = 8
# input columns of the parameter matrix
P_DIR, P_FAST, P_SLOW, P_ATR, P_S, P_X, P_POZ, P_QTY_ATR, P_RISK = range(9)
N_PARAMS = 9

REASON_NAMES = ("ENTRY", "EXIT_SIGNAL", "EXIT_REV", "ENTRY_REV", "STOP", "TARGET")


@njit(**_JIT)
def roll_mean(values, window, minp, out):
    """pandas ``Series.rolling(window, min_periods=minp).mean()`` (Kahan add/remove), same arithmetic, on a bare array."""
    n = values.shape[0]
    comp_add = 0.0
    comp_remove = 0.0
    sum_x = 0.0
    nobs = 0
    neg_ct = 0
    prev_value = 0.0
    same = 0
    prev_end = 0
    ra = 0
    rr0 = 0
    rr1 = 0
    if minp < 1:
        minp = 1
    for i in range(n):
        e = i + 1
        s = e - window
        if s < 0:
            s = 0
        if i == 0 or s >= prev_end:
            prev_value = values[s]
            same = 0
            comp_add = 0.0
            comp_remove = 0.0
            sum_x = 0.0
            nobs = 0
            neg_ct = 0
            ra = s
            rr0 = 0
            rr1 = 0
        else:
            ps = prev_end - window
            if ps < 0:
                ps = 0
            rr0 = ps
            rr1 = s
            ra = prev_end
        for j in range(rr0, rr1):
            val = values[j]
            if val == val:
                nobs -= 1
                y = -val - comp_remove
                t = sum_x + y
                comp_remove = t - sum_x - y
                sum_x = t
                if val < 0.0 or (val == 0.0 and math.copysign(1.0, val) < 0.0):
                    neg_ct -= 1
        for j in range(ra, e):
            val = values[j]
            if val == val:
                nobs += 1
                y = val - comp_add
                t = sum_x + y
                comp_add = t - sum_x - y
                sum_x = t
                if val < 0.0 or (val == 0.0 and math.copysign(1.0, val) < 0.0):
                    neg_ct += 1
                if val == prev_value:
                    same += 1
                else:
                    same = 1
                prev_value = val
        if nobs >= minp and nobs > 0:
            result = sum_x / nobs
            if same >= nobs:
                result = prev_value
            elif neg_ct == 0 and result < 0:
                result = 0.0
            elif neg_ct == nobs and result > 0:
                result = 0.0
            out[i] = result
        else:
            out[i] = np.nan
        prev_end = e


@njit(**_JIT)
def _round_tick(px, tick):
    if tick > 0.0:
        return math.floor(np.nextafter(px / tick, np.inf)) * tick
    return px


@njit(**_JIT)
def _fill(cash, position, dig, bar, side, qty, px, reason, tick, bpv, cost):
    """One fill: tick-rounded price, cash/position update (+ per-contract cost). Returns the rounded price too."""
    px = _round_tick(px, tick)
    aq = abs(qty)
    if side > 0:
        sq = aq
        sd = 1
    else:
        sq = -aq
        sd = -1
    cash -= sq * px * bpv
    cash -= aq * cost
    position += sq
    dig += (px * float(reason + 1) + aq * 1e-3) + float(bar * sd)
    return cash, position, dig, px


@njit(**_JIT)
def _resolve(side, o, h, l, has_s, stop, has_t, tgt, tick):
    """Exit price / reason for one bar (adaptive open-distance path); (False, 0, -1) when no level was touched."""
    stop_hit = has_s and ((l <= stop) if side > 0 else (h >= stop))
    tgt_hit = has_t and ((h >= tgt) if side > 0 else (l <= tgt))
    if not stop_hit and not tgt_hit:
        return False, 0.0, -1
    ohlc = abs(h - o) <= abs(o - l)
    fav_first = ohlc if side > 0 else (not ohlc)
    pick_tgt = tgt_hit if fav_first else (not stop_hit)
    if pick_tgt:
        if side < 0:
            px = tgt if tgt < o else o
        else:
            px = tgt if tgt > o else o
        reason = 5
    else:
        if side < 0:
            px = stop if stop > o else o
        else:
            px = stop if stop < o else o
        reason = 4
    return True, _round_tick(px, tick), reason


@njit(**_JIT)
def _put(tb, ts_, tq, tp, trs, k, bar, side, qty, px, reason):
    tb[k] = bar
    ts_[k] = side
    tq[k] = qty
    tp[k] = px
    trs[k] = reason
    return k + 1


@njit(**_JIT)
def _simulate(dir_, fast, slow, atr_p, s, x, poz, qty_atr, risk, ign, cost, start_cash,
              close, tr, op, hi, lo, ws, we, mo, mh, ml, has_min, tick, bpv,
              work, sig_bar, sig_e, sig_x, sig_q, eb, sv, tv,
              rec_on, tb, tside, tq, tp, trs):
    """Run ONE strategy.  Returns (fills, position, ending_equity, ambiguous, resolved, digest, sharpe, max_drawdown).

    When ``rec_on`` the fills are also written to tb/tside/tq/tp/trs (bar, side, qty, price, reason code)."""
    n = close.shape[0]
    fma = work[0]
    sma = work[1]
    atr = work[2]
    qa = work[3]
    stop_on = s > 0
    tgt_on = x > 0
    roll_mean(close, fast, fast, fma)
    roll_mean(close, slow, slow, sma)
    roll_mean(tr, atr_p, atr_p, atr)
    if poz == -2:
        roll_mean(tr, qty_atr, 1, qa)

    # ---- pass 1: cross bars (the only bars where a signal can exist) -> signals, quantities, brackets
    nsig = 0
    neb = 0
    regime = np.nan
    for i in range(n):
        prev_regime = regime
        diff = fma[i] - sma[i]
        sg = np.nan
        if diff == diff:
            sg = 1.0 if diff > 0 else (-1.0 if diff < 0 else np.nan)
        if sg == sg:
            regime = sg
        if i < ign:
            continue
        up = regime == 1.0 and prev_regime == -1.0
        dn = regime == -1.0 and prev_regime == 1.0
        if not up and not dn:
            continue
        a = atr[i]
        ready = (a == a) and (a > 0.0)
        e = 0
        if dir_ != 0 and up and ready:
            e = 1
        if dir_ != 1 and dn and ready:
            e = -1
        xx = 0
        if dir_ == 1:
            xx = 1 if dn else 0
        elif dir_ == 0:
            xx = 1 if up else 0
        if e == 0 and xx == 0:
            continue
        if poz == -2:
            q0 = qa[i]
            raw = (risk / (q0 * bpv)) if q0 > 0.0 else np.nan
            q = math.floor(raw + 1.0)
            if np.isinf(q):
                q = np.nan
            if q != q:
                q = 1.0
            if q < 1.0:
                q = 1.0
            r = np.rint(q)
            q = r if r > 1.0 else 1.0
        else:
            q = float(max(1, abs(poz)))
        sig_bar[nsig] = i
        sig_e[nsig] = e
        sig_x[nsig] = xx
        sig_q[nsig] = q
        nsig += 1
        if e != 0 and i + 1 < n:
            fs = float(e)
            eb[neb] = i + 1
            sv[neb] = op[i + 1] - fs * a * s
            tv[neb] = op[i + 1] + fs * a * x
            neb += 1

    # ---- pass 2: event-driven simulation (jumps over idle bars)
    cash = start_cash
    position = 0.0
    dig = 0.0
    pend = 0
    pside = 0
    pq = 0.0
    fills = 0
    amb = 0
    resm = 0
    ntr = 0
    m = -1
    sp = 0
    # running statistics of the bar PnL over the visited bars (idle bars have a PnL of exactly 0)
    prev_eq = start_cash
    peak = start_cash
    maxdd = 0.0
    nv = 0
    mean = 0.0
    m2 = 0.0
    i = sig_bar[0] if nsig > 0 else n
    while i < n:
        o = op[i]
        if pend != 0:
            if pend == 1:
                cash, position, dig, pxr = _fill(cash, position, dig, i, pside, pq, o, 0, tick, bpv, cost)
                fills += 1
                if rec_on:
                    ntr = _put(tb, tside, tq, tp, trs, ntr, i, pside, abs(pq), pxr, 0)
            elif pend == 2:
                if position > 0:
                    qq = abs(position)
                    cash, position, dig, pxr = _fill(cash, position, dig, i, -1, qq, o, 1, tick, bpv, cost)
                    fills += 1
                    if rec_on:
                        ntr = _put(tb, tside, tq, tp, trs, ntr, i, -1, qq, pxr, 1)
                elif position < 0:
                    qq = abs(position)
                    cash, position, dig, pxr = _fill(cash, position, dig, i, 1, qq, o, 1, tick, bpv, cost)
                    fills += 1
                    if rec_on:
                        ntr = _put(tb, tside, tq, tp, trs, ntr, i, 1, qq, pxr, 1)
                position = 0.0
            else:
                if position > 0:
                    qq = abs(position)
                    cash, position, dig, pxr = _fill(cash, position, dig, i, -1, qq, o, 2, tick, bpv, cost)
                    fills += 1
                    if rec_on:
                        ntr = _put(tb, tside, tq, tp, trs, ntr, i, -1, qq, pxr, 2)
                elif position < 0:
                    qq = abs(position)
                    cash, position, dig, pxr = _fill(cash, position, dig, i, 1, qq, o, 2, tick, bpv, cost)
                    fills += 1
                    if rec_on:
                        ntr = _put(tb, tside, tq, tp, trs, ntr, i, 1, qq, pxr, 2)
                cash, position, dig, pxr = _fill(cash, position, dig, i, pside, pq, o, 3, tick, bpv, cost)
                fills += 1
                if rec_on:
                    ntr = _put(tb, tside, tq, tp, trs, ntr, i, pside, abs(pq), pxr, 3)
            pend = 0
        if position != 0.0:
            while m + 1 < neb and eb[m + 1] <= i:
                m += 1
            sval = sv[m] if stop_on else np.nan
            tval = tv[m] if tgt_on else np.nan
            side = 1 if position > 0 else -1
            h = hi[i]
            l = lo[i]
            found = False
            ex_px = 0.0
            ex_reason = -1
            if has_min and stop_on and tgt_on:
                if side > 0:
                    amb_bar = h >= tval and l <= sval
                else:
                    amb_bar = l <= tval and h >= sval
                if amb_bar:
                    amb += 1
                    for j in range(ws[i], we[i]):
                        f, p_, r_ = _resolve(side, mo[j], mh[j], ml[j], True, sval, True, tval, tick)
                        if f:
                            found = True
                            ex_px = p_
                            ex_reason = r_
                            resm += 1
                            break
            if not found:
                found, ex_px, ex_reason = _resolve(side, o, h, l, stop_on, sval, tgt_on, tval, tick)
            if found:
                qq = abs(position)
                cash, position, dig, pxr = _fill(cash, position, dig, i, -side, qq, ex_px, ex_reason, tick, bpv, cost)
                fills += 1
                if rec_on:
                    ntr = _put(tb, tside, tq, tp, trs, ntr, i, -side, qq, pxr, ex_reason)
                position = 0.0
        if sp < nsig and sig_bar[sp] == i:
            if position != 0.0 and sig_x[sp] != 0:
                pend = 2
            dsd = sig_e[sp]
            if dsd != 0:
                if position == 0.0:
                    pend = 1
                    pside = dsd
                    pq = sig_q[sp]
                elif dsd != (1 if position > 0 else -1):
                    pend = 3
                    pside = dsd
                    pq = sig_q[sp]
            sp += 1
        # mark to market at this bar's close
        eq = cash + position * close[i] * bpv
        bp = eq - prev_eq
        prev_eq = eq
        nv += 1
        delta = bp - mean
        mean += delta / nv
        m2 += delta * (bp - mean)
        if eq > peak:
            peak = eq
        if peak - eq > maxdd:
            maxdd = peak - eq
        if pend != 0 or position != 0.0:
            i += 1
            continue
        i = sig_bar[sp] if sp < nsig else n
    # bars that were jumped over are flat: PnL exactly 0 -> merge them into the running mean / variance
    nz = n - nv
    mean_all = mean * nv / n
    m2_all = m2 + mean * mean * nv * nz / n
    var = m2_all / n
    sharpe = 0.0
    if var > 0.0:
        sharpe = mean_all / math.sqrt(var) * math.sqrt(252.0)
    return (float(fills), position, cash + position * close[n - 1] * bpv, float(amb), float(resm), dig, sharpe, maxdd, float(ntr))


@njit(**_JIT)
def run_batch(P, out, close, tr, op, hi, lo, ws, we, mo, mh, ml, has_min, tick, bpv, ign, cost, start_cash):
    """Evaluate every row of P (see P_* column constants) -> out[k, :] (see COL_* constants).  No allocation per strategy."""
    n = close.shape[0]
    work = np.empty((4, n))
    sig_bar = np.empty(n, np.int64)
    sig_e = np.empty(n, np.int64)
    sig_x = np.empty(n, np.int64)
    sig_q = np.empty(n)
    eb = np.empty(n, np.int64)
    sv = np.empty(n)
    tv = np.empty(n)
    d_i = np.empty(1, np.int64)
    d_f = np.empty(1)
    for k in range(P.shape[0]):
        r = _simulate(int(P[k, 0]), int(P[k, 1]), int(P[k, 2]), int(P[k, 3]), P[k, 4], P[k, 5], int(P[k, 6]),
                      int(P[k, 7]), P[k, 8], ign, cost, start_cash,
                      close, tr, op, hi, lo, ws, we, mo, mh, ml, has_min, tick, bpv,
                      work, sig_bar, sig_e, sig_x, sig_q, eb, sv, tv,
                      False, d_i, d_i, d_f, d_f, d_i)
        for c in range(N_OUT):
            out[k, c] = r[c]


@njit(**_JIT)
def run_single(p, close, tr, op, hi, lo, ws, we, mo, mh, ml, has_min, tick, bpv, ign, cost, start_cash):
    """One strategy, with its fills recorded. Returns (record(8), n_fills, bar, side, qty, price, reason)."""
    n = close.shape[0]
    work = np.empty((4, n))
    sig_bar = np.empty(n, np.int64)
    sig_e = np.empty(n, np.int64)
    sig_x = np.empty(n, np.int64)
    sig_q = np.empty(n)
    eb = np.empty(n, np.int64)
    sv = np.empty(n)
    tv = np.empty(n)
    cap = 3 * n + 8                       # at most 2 fills per signal + 1 protective exit per entry
    tb = np.empty(cap, np.int64)
    tside = np.empty(cap, np.int64)
    tq = np.empty(cap)
    tp = np.empty(cap)
    trs = np.empty(cap, np.int64)
    r = _simulate(int(p[0]), int(p[1]), int(p[2]), int(p[3]), p[4], p[5], int(p[6]), int(p[7]), p[8], ign, cost, start_cash,
                  close, tr, op, hi, lo, ws, we, mo, mh, ml, has_min, tick, bpv,
                  work, sig_bar, sig_e, sig_x, sig_q, eb, sv, tv,
                  True, tb, tside, tq, tp, trs)
    rec = np.empty(N_OUT)
    for c in range(N_OUT):
        rec[c] = r[c]
    return rec, int(r[8]), tb, tside, tq, tp, trs


@njit(**_JIT)
def bars_from_fills(n, k, tb, tside, tq, tp, close, bpv, cost, start_cash):
    """Rebuild the per-bar accounting (position, cash, equity, bar PnL) and per-fill position/commission from the fill list.
    Cash is updated fill by fill in the engine's own order, so the values are bit-identical to the DataFrame engine's."""
    pos = np.empty(n)
    cash = np.empty(n)
    eq = np.empty(n)
    bp = np.empty(n)
    pos_after = np.empty(k)
    comm = np.empty(k)
    c = start_cash
    p = 0.0
    prev = start_cash
    j = 0
    for i in range(n):
        while j < k and tb[j] == i:
            sq = tq[j] if tside[j] > 0 else -tq[j]
            cm = tq[j] * cost
            c -= sq * tp[j] * bpv
            c -= cm
            p += sq
            pos_after[j] = p
            comm[j] = cm
            j += 1
        e = c + p * close[i] * bpv
        pos[i] = p
        cash[i] = c
        eq[i] = e
        bp[i] = e - prev
        prev = e
    return pos, cash, eq, bp, pos_after, comm


@njit(**_JIT)
def dual_ma_signals(close, op, tr, dir_, fast, slow, atr_p, s, x, poz, qty_atr, risk, bpv):
    """The strategy's dense signal arrays (what ``generateDualMACrossSignals`` returns, as numpy):
    entry_side, qty, exit_signal, stop_value, target_value, fast MA, slow MA, ATR."""
    n = close.shape[0]
    fma = np.empty(n)
    sma = np.empty(n)
    atr = np.empty(n)
    qa = np.empty(n)
    roll_mean(close, fast, fast, fma)
    roll_mean(close, slow, slow, sma)
    roll_mean(tr, atr_p, atr_p, atr)
    roll_mean(tr, qty_atr, 1, qa)
    entry = np.zeros(n, np.int64)
    exitsig = np.zeros(n, np.int64)
    qty = np.empty(n)
    stop = np.full(n, np.nan)
    tgt = np.full(n, np.nan)
    regime = np.nan
    last_sv = np.nan
    last_tv = np.nan
    for i in range(n):
        prev_regime = regime
        diff = fma[i] - sma[i]
        sg = np.nan
        if diff == diff:
            sg = 1.0 if diff > 0 else (-1.0 if diff < 0 else np.nan)
        if sg == sg:
            regime = sg
        up = regime == 1.0 and prev_regime == -1.0
        dn = regime == -1.0 and prev_regime == 1.0
        a = atr[i]
        ready = (a == a) and (a > 0.0)
        if dir_ != 0 and up and ready:
            entry[i] = 1
        if dir_ != 1 and dn and ready:
            entry[i] = -1
        if dir_ == 1:
            exitsig[i] = 1 if dn else 0
        elif dir_ == 0:
            exitsig[i] = 1 if up else 0
        if poz == -2:
            q0 = qa[i]
            raw = (risk / (q0 * bpv)) if q0 > 0.0 else np.nan
            q = math.floor(raw + 1.0)
            if np.isinf(q):
                q = np.nan
            if q != q:
                q = 1.0
            if q < 1.0:
                q = 1.0
            qty[i] = q
        else:
            qty[i] = float(max(1, abs(poz)))
        if i > 0 and entry[i - 1] != 0:
            fs = float(entry[i - 1])
            last_sv = op[i] - fs * atr[i - 1] * s
            last_tv = op[i] + fs * atr[i - 1] * x
        if s > 0:
            stop[i] = last_sv
        if x > 0:
            tgt[i] = last_tv
    return entry, qty, exitsig, stop, tgt, fma, sma, atr
