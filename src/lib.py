"""共用的回测工具：逐月调仓引擎、三种组合的权重规则、统计函数。"""
import pandas as pd, numpy as np

def grp_corr(a, b, key):
    """按 key 分组计算 a 与 b 的相关系数（不用 apply，各版本 pandas 通用）"""
    d = pd.DataFrame({'a': a, 'b': b, 'k': key}).dropna()
    g = d.groupby('k')
    da = d['a'] - g['a'].transform('mean'); db = d['b'] - g['b'].transform('mean')
    num = (da * db).groupby(d['k']).sum()
    den = np.sqrt((da ** 2).groupby(d['k']).sum() * (db ** 2).groupby(d['k']).sum())
    return num / den

def rank_ic(df, col, ret_rank_col='rr', key='date'):
    """每月：信号排名 与 下月收益排名 的相关系数"""
    return grp_corr(df.groupby(key)[col].rank(), df[ret_rank_col], df[key])

def wavg(df, val, w, keys):
    """按 keys 分组的加权平均"""
    d = df.dropna(subset=[val, w]); k = [d[x] for x in keys]
    return (d[val] * d[w]).groupby(k).sum() / d[w].groupby(k).sum()

def make_engine(u):
    """u: 股票池面板（含 permno,date,r,mktcap,prc,gsector 和各种分数列）。返回 run(weight_fn, cost_bps)"""
    dates = sorted(u['date'].unique())
    by = {d: g.set_index('permno') for d, g in u.groupby('date')}
    def run(weight_fn, cost_bps=10):
        """逐月：算目标权重 -> 和漂移后的旧权重比较得到换手 -> 记录下月收益"""
        prev = pd.Series(dtype=float); out = []
        for d in dates:
            g = by[d]
            w = weight_fn(g, prev)                                # 目标权重（和为 1；多空组合和为 0）
            allp = w.index.union(prev.index)
            trade = (w.reindex(allp, fill_value=0) - prev.reindex(allp, fill_value=0)).abs().sum()
            gross = (w * g['r'].reindex(w.index).fillna(0)).sum()
            out.append((d, gross, trade, len(w[w != 0])))
            # 持有一个月后的权重（随股价漂移）
            r = g['r'].reindex(w.index).fillna(0)
            if abs(w.sum()) > 1e-9:
                prev = w * (1 + r) / (1 + gross)
            else:
                prev = w * (1 + r); prev[prev > 0] /= prev[prev > 0].sum(); prev[prev < 0] /= -prev[prev < 0].sum()
        o = pd.DataFrame(out, columns=['date', 'gross', 'trade', 'n']).set_index('date')
        o.index = o.index + pd.offsets.MonthEnd(1)                # 改成收益实现的月份
        o['net'] = o['gross'] - o['trade'] * cost_bps / 1e4
        return o
    return run

def w_bench(g, prev):
    return g['mktcap'] / g['mktcap'].sum()
def w_equal(g, prev):
    return pd.Series(1 / len(g), index=g.index)
def mk_ls(score):
    def f(g, prev):
        pct = g[score].rank(pct=True)
        w = pd.Series(0.0, index=g.index)
        w[pct > 0.8] = 1 / (pct > 0.8).sum(); w[pct <= 0.2] = -1 / (pct <= 0.2).sum()
        return w[w != 0]
    return f
def mk_top(score, n=100, buf=200, sec_cap=25, min_prc=5):
    def f(g, prev):
        e = g[g['prc'] >= min_prc]
        rank = e[score].rank(ascending=False)
        held = [i for i in prev.index if i in e.index and rank[i] <= buf]     # 缓冲：仍在前 200 的不换
        cnt = e.loc[held, 'gsector'].value_counts().to_dict()
        pick = list(held)
        for i in rank.sort_values().index:
            if len(pick) >= n: break
            if i in held: continue
            s = e.at[i, 'gsector']
            if cnt.get(s, 0) >= sec_cap: continue
            pick.append(i); cnt[s] = cnt.get(s, 0) + 1
        if len(pick) > n:                                                     # 缓冲保留的超过 n 只：留排名最好的 n 只
            pick = list(rank.loc[pick].sort_values().index[:n])
        return pd.Series(1 / len(pick), index=pick)
    return f
def mk_tilt(score, k=0.5):
    def f(g, prev):
        w = g['mktcap'] / g['mktcap'].sum() * (1 + k * g[score].clip(-2, 2))
        return w / w.sum()
    return f

def nw_t(x, L=3):
    x = np.asarray(x, float); n = len(x); e = x - x.mean(); v = (e @ e) / n
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(v / n)
def ff4_alpha(x, ff):
    """对市场、规模、价值、动量四个公开因子回归，看剩下的超额收益（年化）及其 t 值"""
    F = ff.loc[x.index, ['mktrf', 'smb', 'hml', 'umd']].astype(float)
    X = np.column_stack([np.ones(len(F)), F.values]); y = x.values
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    n, k = X.shape; XtXi = np.linalg.inv(X.T @ X); S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, 4):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]); S += (1 - L / 4) * (G + G.T)
    V = XtXi @ S @ XtXi
    return b[0] * 12, b[0] / np.sqrt(V[0, 0]), b[1:]

def block_boot_sharpe_diff(a, b, block=12, n=2000, seed=0):
    """两条月收益序列的夏普之差（a - b）的 block bootstrap 置信区间"""
    x = pd.concat([a, b], axis=1).dropna().values; T = len(x); rng = np.random.default_rng(seed)
    sh = lambda v: v.mean(0) / v.std(0) * np.sqrt(12)
    out = []
    for _ in range(n):
        st = rng.integers(0, T, size=T // block + 1)
        idx = np.concatenate([np.arange(s, s + block) % T for s in st])[:T]
        s_ = sh(x[idx]); out.append(s_[0] - s_[1])
    d = sh(x)
    return d[0] - d[1], np.percentile(out, 5), np.percentile(out, 95)
