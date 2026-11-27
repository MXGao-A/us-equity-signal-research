"""
第 5 步：信号合成 + 组合回测。
总分的合成规则在看任何结果之前就定好：
  每类信号内部等权 -> 五类等权（"等权总分"）
  对照：按过去 60 个月各类 IC 加权（负的记 0，单类上限 40%）（"IC 加权总分"）
三种组合：
  多空    总分最高 20% 等权做多、最低 20% 等权做空（看信号本身，不可直接实盘）
  精选100 总分最高的 100 只等权；已持有的只要还在前 200 就不换；单个板块最多 25 只；股价 >= 5 美元
  倾斜    在市值加权基准上，按总分调高或调低权重：权重 ∝ 基准权重 x (1 + 0.5 x 总分)，总分截断在 ±2
基准：股票池（每月市值前 1000）市值加权。
成本：每买卖 1 美元付 10 个基点（另报 20、30）。
"""
import pandas as pd, numpy as np, json, os
from lib import *
HOLDOUT = os.environ.get('HOLDOUT') == '1'
END = '2025-12-31' if HOLDOUT else '2021-12-31'
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)

u = pd.read_parquet('out/sig.parquet')
ff = pd.read_parquet('out/ff.parquet').set_index('date')
CATS = list(json.load(open('out/cats.json')).keys())
u = u[u['date'] <= END].copy()
last_sig = u['date'].max()
u = u[(u['date'] < pd.Timestamp('2025-12-31'))]              # 最后一个月没有下月收益
u['r'] = u['ret_fwd'].fillna(0.0)                            # 极少数缺失：按 0 处理（视同按最后价格卖出）

# ---------------------------------------------------------------- 总分
u['score_eq'] = u[['n_' + c for c in CATS]].mean(axis=1)
u['rr'] = u.groupby('date')['ret_fwd'].rank()
def ic_of(col):
    return rank_ic(u, col)
IC = pd.DataFrame({c: ic_of('n_' + c) for c in CATS})
W = IC.shift(1).rolling(60, min_periods=36).mean().clip(lower=0)   # t 月只用 t-1 及以前的 IC（其收益在 t 月末已实现）
W = W.div(W.sum(axis=1).replace(0, np.nan), axis=0)
for _ in range(5):                                                 # 单类上限 40%
    W = W.clip(upper=0.4); W = W.div(W.sum(axis=1), axis=0)
W = W.fillna(1 / len(CATS))
Wl = W.reindex(u['date']).values
u['score_ic'] = (u[['n_' + c for c in CATS]].values * Wl).sum(axis=1)
for s in ['score_eq', 'score_ic']:
    u[s] = u[s] / u.groupby('date')[s].transform('std')
W.to_csv('out/ic_weights.csv')

run = make_engine(u)
RES = {'基准(市值加权)': run(w_bench, 0), '等权股票池': run(w_equal)}
for tag, sc in [('等权总分', 'score_eq'), ('IC加权总分', 'score_ic')]:
    RES[f'多空-{tag}'] = run(mk_ls(sc))
    RES[f'精选100-{tag}'] = run(mk_top(sc))
    RES[f'倾斜-{tag}'] = run(mk_tilt(sc))
for c in CATS:
    RES[f'多空-单类{c}'] = run(mk_ls('n_' + c))

# ---------------------------------------------------------------- 评价
rf = ff['rf']; B = RES['基准(市值加权)']['net']
def stats(name, a, b):
    o = RES[name].loc[a:b]; r = o['net']; ls = name.startswith('多空')
    yrs = len(r) / 12
    d = {'年化收益': (1 + r).prod() ** (1 / yrs) - 1, '年化波动': r.std() * np.sqrt(12)}
    ex = r if ls else r - rf.reindex(r.index)
    d['夏普'] = ex.mean() / r.std() * np.sqrt(12)
    if not ls:
        act = r - B.reindex(r.index)
        d['超额(年化)'] = act.mean() * 12; d['跟踪误差'] = act.std() * np.sqrt(12)
        d['信息比率'] = d['超额(年化)'] / d['跟踪误差'] if d['跟踪误差'] > 1e-9 else np.nan
        d['超额t值'] = nw_t(act) if act.std() > 1e-12 else np.nan
        cum = (1 + act).cumprod(); d['相对最大回撤'] = (cum / cum.cummax() - 1).min()
        d['跑赢月份占比'] = (act > 0).mean()
        al, t, _ = ff4_alpha(ex, ff); d['四因子alpha'] = al; d['alpha t值'] = t
    else:
        cum = (1 + r).cumprod(); d['相对最大回撤'] = (cum / cum.cummax() - 1).min()
        al, t, _ = ff4_alpha(r, ff); d['四因子alpha'] = al; d['alpha t值'] = t
    d['年换手(单边)'] = o['trade'].mean() * 12 / 2
    d['成本前年化'] = o['gross'].mean() * 12
    return d

PER = {'设计期 1990-1999': ('1990-02-01', '1999-12-31'), '样本外 2000-2021': ('2000-01-01', '2021-12-31')}
if HOLDOUT:
    PER['留出期 2022-2025'] = ('2022-01-01', '2025-12-31'); PER['全程 1990-2025'] = ('1990-02-01', '2025-12-31')
pd.set_option('display.width', 320, 'display.max_columns', 40)
ALLT = {}
for pn, (a, b) in PER.items():
    T = pd.DataFrame({n: stats(n, a, b) for n in RES}).T
    ALLT[pn] = T
    log(f'\n===== {pn} ====='); log(T.round(3).to_string())

log('\n===== 总分的 IC =====')
for sc in ['score_eq', 'score_ic']:
    ic = ic_of(sc)
    log(sc, {pn: (round(ic.loc[a:b].mean(), 4), round(nw_t(ic.loc[a:b].dropna()), 2)) for pn, (a, b) in PER.items()})

log('\n===== 成本敏感性：精选100-等权总分，样本外超额(年化) =====')
for c in [0, 10, 20, 30]:
    o = run(mk_top('score_eq'), c)['net']; a, b = PER['样本外 2000-2021']
    log(f'  成本 {c}bp: 超额 {((o - B).loc[a:b].mean() * 12):.4f}')

tag = 'holdout' if HOLDOUT else 'dev'
pd.concat(ALLT).to_csv(f'out/portfolio_stats_{tag}.csv')
pd.DataFrame({n: RES[n]['net'] for n in RES}).to_csv(f'out/portfolio_returns_{tag}.csv')
pd.DataFrame({n: RES[n]['trade'] for n in RES}).to_csv(f'out/portfolio_trades_{tag}.csv')
u[['permno', 'date', 'score_eq', 'score_ic']].to_parquet('out/scores.parquet')
open(f'out/log_05_{tag}.txt', 'w').write('\n'.join(LOG))
