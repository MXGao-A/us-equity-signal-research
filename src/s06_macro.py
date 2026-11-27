"""
第 6 步：宏观状态分析。
研究对象：五类信号的多空收益（最高 20% 减最低 20%，成本前）、等权总分的多空收益、市场超额收益。
时间约定：t 月末已知的宏观状态，对应 t+1 月的因子收益。所有阈值要么是固定的经济含义（0、20、3%），
          要么只用当时之前的数据，不使用未来信息。
内容：
  A. 13 种状态划分下，各因子的条件表现 + 差异检验 + 多重检验校正
  B. 16 个宏观变量对下月因子收益的预测回归（样本内 t 值 + 样本外 R2）
  C. 7 种择时规则的回测，和不择时比较
  D. 把择时用到选股组合上
"""
import pandas as pd, numpy as np, json, os
from scipy import stats as st
from lib import *
HOLDOUT = os.environ.get('HOLDOUT') == '1'
END = '2025-12-31' if HOLDOUT else '2021-12-31'
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)
pd.set_option('display.width', 320, 'display.max_columns', 40)

u = pd.read_parquet('out/sig.parquet')
ff = pd.read_parquet('out/ff.parquet').set_index('date')
CATS = list(json.load(open('out/cats.json')).keys())
u = u[(u['date'] <= END) & (u['date'] < '2025-12-31')].copy()
u['r'] = u['ret_fwd'].fillna(0.0)
u['score_eq'] = u[['n_' + c for c in CATS]].mean(axis=1)

# ------------------------------------------------------------ 因子收益（按收益实现的月份索引）
def ls(col, q=0.2):
    pct = u.groupby('date')[col].rank(pct=True)
    x = u[pct > 1 - q].groupby('date')['r'].mean() - u[pct <= q].groupby('date')['r'].mean()
    x.index = x.index + pd.offsets.MonthEnd(1); return x
F = pd.DataFrame({c: ls('n_' + c) for c in CATS})
F['composite'] = ls('score_eq')
F['MKT'] = ff['mktrf'].reindex(F.index)
FAC = list(F.columns)

# ------------------------------------------------------------ 宏观变量（t 月末已知）
m = pd.read_parquet('data/macro.parquet')
m.index = pd.to_datetime(m.index)
m['NFCI'] = m['NFCI'].shift(1)        # 周频指数、且历史值会被重估：保守起见整体滞后一个月
m['ICSA'] = m['ICSA'].shift(1)        # 月内最后一周的数字下月初才公布
m['UNRATE'] = m['UNRATE'].ffill(limit=1); m['CPIAUCSL'] = m['CPIAUCSL'].ffill(limit=1)   # 2025 年停摆缺口
mk_tot = (ff['mktrf'] + ff['rf']).reindex(pd.date_range('1984-01-31', ff.index.max(), freq=pd.offsets.MonthEnd()))
X = pd.DataFrame(index=m.index)
X['NFCI'] = m['NFCI']
X['dNFCI3'] = m['NFCI'] - m['NFCI'].shift(3)
X['BAA10Y'] = m['BAA10Y']
X['dBAA3'] = m['BAA10Y'] - m['BAA10Y'].shift(3)
X['VIX'] = m['VIXCLS']
X['T10Y2Y'] = m['T10Y2Y']
X['dDGS10_6'] = m['DGS10'] - m['DGS10'].shift(6)
X['dFF6'] = m['FEDFUNDS'] - m['FEDFUNDS'].shift(6)
X['INDPRO'] = m['INDPRO']
X['dINDPRO6'] = m['INDPRO'] - m['INDPRO'].shift(6)
u3 = m['UNRATE'].rolling(3).mean()
X['SAHM'] = u3 - u3.shift(1).rolling(12).min()
X['dUNRATE6'] = m['UNRATE'] - m['UNRATE'].shift(6)
X['CPI'] = m['CPIAUCSL']
X['dCPI6'] = m['CPIAUCSL'] - m['CPIAUCSL'].shift(6)
X['dICSA6'] = np.log(m['ICSA'].rolling(3).mean()) - np.log(m['ICSA'].rolling(3).mean().shift(6))
X['dOIL6'] = np.log(m['DCOILWTICO']) - np.log(m['DCOILWTICO'].shift(6))
X['MKT12'] = np.log1p(mk_tot).rolling(12).sum().reindex(X.index)
X['MKT24'] = np.log1p(mk_tot).rolling(24).sum().reindex(X.index)

# ------------------------------------------------------------ 状态划分
S = pd.DataFrame(index=X.index)
lab = lambda cond, a, b, valid: pd.Series(np.where(cond, a, b), index=X.index).where(valid)
S['资金松紧'] = lab(X['NFCI'] > 0, '紧', '松', X['NFCI'].notna())
S['资金方向'] = lab(X['dNFCI3'] > 0, '收紧中', '放松中', X['dNFCI3'].notna())
S['信用利差'] = lab(X['dBAA3'] > 0, '扩大', '收窄', X['dBAA3'].notna())
S['恐慌程度'] = lab(X['VIX'] > 20, '高', '低', X['VIX'].notna())
S['收益率曲线'] = lab(X['T10Y2Y'] < 0, '倒挂', '正常', X['T10Y2Y'].notna())
S['长端利率'] = lab(X['dDGS10_6'] > 0, '上行', '下行', X['dDGS10_6'].notna())
S['货币政策'] = pd.Series(np.where(X['dFF6'] > 0.25, '加息', np.where(X['dFF6'] < -0.25, '降息', '不变')), index=X.index).where(X['dFF6'].notna())
S['增长方向'] = lab(X['dINDPRO6'] > 0, '上行', '下行', X['dINDPRO6'].notna())
S['就业'] = lab(X['SAHM'] >= 0.5, '恶化', '正常', X['SAHM'].notna())
S['通胀方向'] = lab(X['dCPI6'] > 0, '上行', '下行', X['dCPI6'].notna())
S['通胀水平'] = lab(X['CPI'] > 0.03, '高于3%', '低于3%', X['CPI'].notna())
S['市场趋势'] = lab(X['MKT12'] < 0, '过去一年下跌', '过去一年上涨', X['MKT12'].notna())
quad = {('上行', '下行'): '复苏', ('上行', '上行'): '过热', ('下行', '上行'): '滞胀', ('下行', '下行'): '衰退'}
S['增长x通胀'] = [quad.get((a, b), np.nan) for a, b in zip(S['增长方向'], S['通胀方向'])]
S['官方衰退(事后)'] = lab(m['USREC'] > 0.5, '衰退', '非衰退', m['USREC'].notna())

# 对齐到收益月份：t 月末的状态 -> t+1 月的收益
Sx = S.shift(1).reindex(F.index); Xx = X.shift(1).reindex(F.index)
S.to_csv('out/macro_states.csv'); X.to_csv('out/macro_vars.csv')

def nw_t(x, L=3):
    x = np.asarray(x, float); n = len(x); e = x - x.mean(); v = (e @ e) / n
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(v / n)
def ols_nw(y, x, L=3):
    """y = a + b x 的 b 及其 Newey-West t 值"""
    d = pd.concat([y, x], axis=1).dropna(); yy = d.iloc[:, 0].values; xx = d.iloc[:, 1].values
    Xm = np.column_stack([np.ones(len(xx)), xx]); b = np.linalg.lstsq(Xm, yy, rcond=None)[0]; e = yy - Xm @ b
    XtXi = np.linalg.inv(Xm.T @ Xm); Sg = (Xm * e[:, None]).T @ (Xm * e[:, None])
    for k in range(1, L + 1):
        G = (Xm[k:] * e[k:, None]).T @ (Xm[:-k] * e[:-k, None]); Sg += (1 - k / (L + 1)) * (G + G.T)
    V = XtXi @ Sg @ XtXi
    return b[1], b[1] / np.sqrt(V[1, 1]), len(yy)
def bh(pvals, q=0.10):
    """Benjamini-Hochberg：控制错误发现率，返回通过的布尔数组"""
    p = np.asarray(pvals); n = len(p); o = np.argsort(p); thr = q * np.arange(1, n + 1) / n
    ok = p[o] <= thr; k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    out = np.zeros(n, bool); out[o[:k]] = True; return out

# ============================================================ A. 条件表现
log('=' * 30, 'A. 各状态下的因子表现（年化收益 %）', '=' * 30)
log(f'样本: {F.index.min().date()} ~ {F.index.max().date()}, {len(F)} 个月')
tests = []
A_tables = {}
for sname in S.columns:
    s = Sx[sname]; states = [x for x in pd.unique(s.dropna())]
    rows = {}
    for stt in states:
        sub = F[s == stt]
        rows[f'{stt} (n={len(sub)})'] = (sub.mean() * 12 * 100).round(1)
    T = pd.DataFrame(rows).T
    if len(states) == 2:
        a, b = states
        dummy = (s == a).astype(float).where(s.notna())
        tt = {}
        for f in FAC:
            coef, t, n = ols_nw(F[f], dummy)
            tt[f] = t
            if sname != '官方衰退(事后)':
                tests.append({'状态': sname, '对比': f'{a} - {b}', '因子': f, '年化差(%)': coef * 12 * 100, 't': t, 'p': 2 * (1 - st.norm.cdf(abs(t)))})
        T.loc[f'差异 t 值 ({a} - {b})'] = pd.Series(tt).round(2)
    else:
        pv = {f: st.f_oneway(*[F.loc[s == x, f].dropna() for x in states])[1] for f in FAC}
        T.loc['各状态是否不同 (p 值)'] = pd.Series(pv).round(3)
    A_tables[sname] = T
    log(f'\n--- {sname} ---'); log(T.to_string())
tests = pd.DataFrame(tests)
tests['通过校正'] = bh(tests['p'].values, 0.10)
log(f'\n两状态对比共 {len(tests)} 项检验; 未校正 |t|>1.96 的 {int((tests.t.abs() > 1.96).sum())} 项 (纯偶然预期 {len(tests) * 0.05:.0f} 项); '
    f'通过错误发现率 10% 校正的 {int(tests["通过校正"].sum())} 项')
log(tests.reindex(tests.t.abs().sort_values(ascending=False).index).head(15).round(2).to_string(index=False))
tests.to_csv('out/macro_regime_tests.csv', index=False)
pd.concat(A_tables).to_csv('out/macro_regime_tables.csv')

# 因子相关性随状态的变化
log('\n--- 五类因子两两相关系数的平均值，按状态 ---')
for sname in ['资金松紧', '恐慌程度', '市场趋势', '官方衰退(事后)']:
    s = Sx[sname]; o = {}
    for stt in pd.unique(s.dropna()):
        c = F.loc[s == stt, CATS].corr().values; o[stt] = c[np.triu_indices(len(CATS), 1)].mean()
    log(f'{sname}: ' + ', '.join(f'{k} {v:.2f}' for k, v in o.items()))

# ============================================================ B. 预测回归
log('\n' + '=' * 30, 'B. 宏观变量预测下月因子收益', '=' * 30)
VARS = [v for v in X.columns if v != 'MKT24']
tmat = pd.DataFrame(index=VARS, columns=FAC, dtype=float); pmat = tmat.copy()
for v in VARS:
    for f in FAC:
        b, t, n = ols_nw(F[f], Xx[v]); tmat.loc[v, f] = t; pmat.loc[v, f] = 2 * (1 - st.norm.cdf(abs(t)))
log('样本内 t 值（|t|>2 才算有点意思）'); log(tmat.round(2).to_string())
pp = pmat.values.ravel(); okb = bh(pp, 0.10)
log(f'共 {len(pp)} 项; 未校正 |t|>1.96 的 {int((tmat.abs().values > 1.96).sum())} 项 (纯偶然预期 {len(pp) * 0.05:.0f} 项); 通过 10% 错误发现率校正 {int(okb.sum())} 项')
tmat.to_csv('out/macro_pred_tstats.csv')

def oos_r2(y, x, start='2000-01-31', min_n=60):
    """逐月扩展窗口回归做预测，与"用历史均值预测"相比的样本外 R2"""
    d = pd.concat([y, x], axis=1).dropna(); d.columns = ['y', 'x']
    e1, e0 = [], []
    for i in range(len(d)):
        if d.index[i] < pd.Timestamp(start) or i < min_n: continue
        tr = d.iloc[:i]; b = np.polyfit(tr['x'], tr['y'], 1)
        e1.append(d['y'].iloc[i] - (b[0] * d['x'].iloc[i] + b[1])); e0.append(d['y'].iloc[i] - tr['y'].mean())
    return 1 - np.sum(np.square(e1)) / np.sum(np.square(e0)) if e0 else np.nan
r2 = pd.DataFrame({f: {v: oos_r2(F[f], Xx[v]) for v in VARS} for f in FAC})
log('\n样本外 R2 (%)，2000 年起逐月预测；为正表示比"猜历史均值"好'); log((r2 * 100).round(2).to_string())
log(f'样本外 R2 为正的: {int((r2.values > 0).sum())} / {r2.size}')
r2.to_csv('out/macro_pred_oos_r2.csv')

# ============================================================ C. 择时规则
log('\n' + '=' * 30, 'C. 择时规则回测（对象：五类因子的多空收益）', '=' * 30)
Fc = F[CATS]; K = len(CATS); idx = Fc.index
def cap_norm(w, cap=0.4):
    w = np.clip(np.asarray(w, float), 0, None)
    if w.sum() <= 0: return np.full(len(w), 1 / len(w))
    w = w / w.sum()
    for _ in range(10):
        w = np.minimum(w, cap); w = w / w.sum()
    return w
def rule_static(i): return np.full(K, 1 / K)
def mk_regime_rule(sname, min_n=24):
    s = Sx[sname]
    def f(i):
        cur = s.iloc[i]; hist = Fc.iloc[:i]; hs = s.iloc[:i]
        if pd.isna(cur) or i < 60: return np.full(K, 1 / K)
        sub = hist[hs == cur]
        if len(sub) < min_n: sub = hist
        return cap_norm(sub.mean() / sub.std())
    return f
PRED = ['NFCI', 'dBAA3', 'VIX', 'T10Y2Y', 'dDGS10_6', 'dINDPRO6', 'dCPI6', 'MKT12']
def rule_ridge(i, lam=100.0, min_n=120):
    """用 8 个宏观变量对每类因子做岭回归预测（强收缩），权重正比于 预测收益/波动"""
    if i < min_n: return np.full(K, 1 / K)
    Xh = Xx[PRED].iloc[:i]; ok = Xh.notna().all(axis=1); xc = Xx[PRED].iloc[i]
    if xc.isna().any() or ok.sum() < min_n: return np.full(K, 1 / K)
    Xh = Xh[ok]; mu, sd = Xh.mean(), Xh.std(); Z = ((Xh - mu) / sd).values; z = ((xc - mu) / sd).values
    w = []
    for c in CATS:
        y = Fc[c].iloc[:i][ok].values; ybar = y.mean()
        b = np.linalg.solve(Z.T @ Z + lam * np.eye(len(PRED)), Z.T @ (y - ybar))
        w.append((ybar + z @ b) / y.std())
    return cap_norm(w)
def rule_mom_protect(i):
    """文献里的动量崩盘保护：市场过去两年下跌时，不持有动量"""
    w = np.full(K, 1 / K)
    v = Xx['MKT24'].iloc[i]
    if pd.notna(v) and v < 0:
        w[CATS.index('momentum')] = 0; w = w / w.sum()
    return w
def rule_fac_mom(i):
    """不含宏观信息的对照：按各因子过去 12 个月的收益加权"""
    if i < 12: return np.full(K, 1 / K)
    return cap_norm(Fc.iloc[i - 12:i].mean())
RULES = {'不择时(等权)': rule_static,
         '按资金松紧': mk_regime_rule('资金松紧'), '按恐慌程度': mk_regime_rule('恐慌程度'),
         '按信用利差': mk_regime_rule('信用利差'), '按增长x通胀': mk_regime_rule('增长x通胀'),
         '按市场趋势': mk_regime_rule('市场趋势'),
         '多变量岭回归': rule_ridge, '动量崩盘保护': rule_mom_protect, '因子动量(对照)': rule_fac_mom}
WTS = {n: pd.DataFrame([f(i) for i in range(len(idx))], index=idx, columns=CATS) for n, f in RULES.items()}
TR = pd.DataFrame({n: (WTS[n] * Fc).sum(axis=1) for n in RULES})
# 整体仓位缩放：资金偏紧时减半
TR['资金紧时减半仓'] = TR['不择时(等权)'] * np.where(Sx['资金松紧'] == '紧', 0.5, 1.0)
PER = {'设计期 90-99': ('1990-02-01', '1999-12-31'), '样本外 00-21': ('2000-01-01', '2021-12-31')}
if HOLDOUT: PER['留出期 22-25'] = ('2022-01-01', '2025-12-31'); PER['样本外+留出 00-25'] = ('2000-01-01', '2025-12-31')
def perf(r):
    cum = (1 + r).cumprod()
    return {'年化收益%': r.mean() * 12 * 100, '年化波动%': r.std() * np.sqrt(12) * 100, '夏普': r.mean() / r.std() * np.sqrt(12),
            '最大回撤%': (cum / cum.cummax() - 1).min() * 100}
for pn, (a, b) in PER.items():
    T = pd.DataFrame({n: perf(TR[n].loc[a:b]) for n in TR}).T
    base = TR['不择时(等权)'].loc[a:b]
    bs = {n: block_boot_sharpe_diff(TR[n].loc[a:b], base) for n in TR if n != '不择时(等权)'}
    T['夏普差'] = pd.Series({n: v[0] for n, v in bs.items()}); T['90%区间下'] = pd.Series({n: v[1] for n, v in bs.items()}); T['90%区间上'] = pd.Series({n: v[2] for n, v in bs.items()})
    T['权重月均变动'] = pd.Series({n: WTS[n].loc[a:b].diff().abs().sum(axis=1).mean() for n in WTS})
    log(f'\n--- {pn} ---'); log(T.round(2).to_string())
    T.to_csv(f'out/macro_timing_{pn.split()[0]}.csv')
TR.to_csv('out/macro_timing_returns.csv')

# ============================================================ D. 用到选股组合上
log('\n' + '=' * 30, 'D. 把择时权重用到"精选100"选股组合', '=' * 30)
DRULES = ['不择时(等权)', '按资金松紧', '按市场趋势', '多变量岭回归', '动量崩盘保护']
for j, n in enumerate(DRULES):
    W = WTS[n].copy(); W.index = W.index - pd.offsets.MonthEnd(1)       # 改回信号月份
    u[f'sc_{j}'] = (u[['n_' + c for c in CATS]].values * W.reindex(u['date']).values).sum(axis=1)
run = make_engine(u)
B = run(w_bench, 0)['net']
res = {n: run(mk_top(f'sc_{j}')) for j, n in enumerate(DRULES)}
for pn, (a, b) in PER.items():
    T = {}
    for n, o in res.items():
        act = (o['net'] - B).loc[a:b]
        T[n] = {'超额(年化)%': act.mean() * 12 * 100, '跟踪误差%': act.std() * np.sqrt(12) * 100, '信息比率': act.mean() / act.std() * np.sqrt(12),
                '相对最大回撤%': ((1 + act).cumprod() / (1 + act).cumprod().cummax() - 1).min() * 100, '年换手(单边)': o['trade'].loc[a:b].mean() * 6}
    log(f'\n--- {pn} ---'); log(pd.DataFrame(T).T.round(2).to_string())

tag = 'holdout' if HOLDOUT else 'dev'
F.to_csv(f'out/factor_returns_{tag}.csv')
open(f'out/log_06_{tag}.txt', 'w').write('\n'.join(LOG))
