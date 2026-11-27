"""
小盘股结果的验证：同一套信号、同一套规则，逐项加上更严格的条件，看超额还剩多少。
  V0  原始：市值第 2001-3000 名，股价 >= 5 美元
  V1  + 财报库收录满两年（去掉"回填"偏差）
  V2  V1 + 去掉成交最清淡的 20%
  V3  V1 + 只留成交最活跃的一半
  V4  V2 + 信号晚一个月才用（检验是否依赖月末价格的偶然波动、以及下单延迟的影响）
成本：分时期设定（每买卖 1 美元）—— 2001 年前 100 个基点，2001-2010 年 50，2011 年起 30；另报统一 100。
对比对象：同一个池子（同样筛选条件）里所有股票的等权平均。
"""
import pandas as pd, numpy as np, json
from lib import *
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)
pd.set_option('display.width', 320, 'display.max_columns', 40)
TAG = 'micro1'                            # 改成 'mid' 可以看中盘（第 1001-2000 名）
CATS = list(json.load(open('out/cats.json')).keys())
ff = pd.read_parquet('out/ff.parquet').set_index('date')
big = pd.read_csv('out/portfolio_returns_holdout.csv', index_col=0, parse_dates=True)['基准(市值加权)']

def nw_t(x, L=3):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x); e = x - x.mean(); v = (e @ e) / n
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(v / n)

u0 = pd.read_parquet(f'out/sig_{TAG}.parquet'); u0 = u0[u0['date'] < '2025-12-31'].copy()
u0['score_eq'] = u0[['n_' + c for c in CATS]].mean(axis=1)
u0['r'] = u0['ret_fwd'].fillna(0.0)
u0['adv_pct'] = u0.groupby('date')['adv3'].rank(pct=True)
lagged = u0[['permno', 'date', 'score_eq']].copy(); lagged['date'] = lagged['date'] + pd.offsets.MonthEnd(1)
u0 = u0.merge(lagged.rename(columns={'score_eq': 'score_lag'}), on=['permno', 'date'], how='left')

seasoned = u0['comp_m'] >= 24
POOLS = {'V0 原始': (u0, 'score_eq'),
         'V1 +收录满两年': (u0[seasoned], 'score_eq'),
         'V2 +去掉最清淡20%': (u0[seasoned & (u0['adv_pct'] > 0.2)], 'score_eq'),
         'V3 +只留最活跃一半': (u0[seasoned & (u0['adv_pct'] > 0.5)], 'score_eq'),
         'V4 V2且信号晚一月': (u0[seasoned & (u0['adv_pct'] > 0.2) & u0['score_lag'].notna()], 'score_lag')}
PER = {'设计期 90-99': ('1990-03-01', '1999-12-31'), '样本外 00-21': ('2000-01-01', '2021-12-31'),
       '留出期 22-25': ('2022-01-01', '2025-12-31'), '其中 11-25': ('2011-01-01', '2025-12-31'), '全程': ('1990-03-01', '2025-12-31')}
def tv_cost(idx):
    return pd.Series(np.where(idx < pd.Timestamp('2001-01-01'), 100, np.where(idx < pd.Timestamp('2011-01-01'), 50, 30)), index=idx) / 1e4

OUT, SER = [], {}
for name, (u, sc) in POOLS.items():
    run = make_engine(u.copy())
    o = run(mk_top(sc), 0); ew = run(w_equal, 0)['gross']
    net = o['gross'] - o['trade'] * tv_cost(o.index); net100 = o['gross'] - o['trade'] * 0.03
    SER[name] = net
    ic = rank_ic(u.assign(rr=u.groupby('date')['ret_fwd'].rank()), sc); ic.index = ic.index + pd.offsets.MonthEnd(1)
    n_pool = u.groupby('date').size().mean()
    for pn, (a, b) in PER.items():
        x = (net - ew).loc[a:b]; x100 = (net100 - ew).loc[a:b]; r = net.loc[a:b]
        OUT.append({'版本': name, '时段': pn, '池内股票数': round(n_pool), 'IC': ic.loc[a:b].mean(), 'IC t': nw_t(ic.loc[a:b]),
                    '组合年化%': ((1 + r).prod() ** (12 / len(r)) - 1) * 100, '超额%(分期成本)': x.mean() * 1200, 't': nw_t(x),
                    '信息比率': x.mean() / x.std() * np.sqrt(12), '超额%(成本300bp)': x100.mean() * 1200, 't ': nw_t(x100),
                    '对大盘基准%': (net - big).loc[a:b].mean() * 1200, '年换手': o['trade'].loc[a:b].mean() * 6})
T = pd.DataFrame(OUT)
for pn in PER:
    log(f'\n===== {pn} ====='); log(T[T['时段'] == pn].drop(columns='时段').set_index('版本').round(2).to_string())
T.to_csv(f'out/{TAG}_check.csv', index=False)

# ---- 是不是只是"小盘 + 便宜"这两个公开因子？对四因子回归
log('\n===== 扣掉市场、规模、价值、动量四个公开因子后的剩余收益（年化 %，V2，分期成本）=====')
net = SER['V2 +去掉最清淡20%']
rows = {}
for pn, (a, b) in PER.items():
    ex = (net - ff['rf'].reindex(net.index)).loc[a:b].dropna()
    al, t, be = ff4_alpha(ex, ff)
    rows[pn] = {'alpha%': al * 100, 't': t, '市场': be[0], '规模': be[1], '价值': be[2], '动量': be[3]}
log(pd.DataFrame(rows).T.round(2).to_string())

# ---- 结果是否靠少数极端收益撑起来：把每月收益截断在 -50% ~ +50% 后重算
u, sc = POOLS['V2 +去掉最清淡20%']
uc = u.copy(); uc['r'] = uc['r'].clip(-0.5, 0.5)
run = make_engine(uc); oc = run(mk_top(sc), 0); ewc = run(w_equal, 0)['gross']
xc = (oc['gross'] - oc['trade'] * tv_cost(oc.index) - ewc)
log(f"\n收益截断在 ±50% 后，V2 全程超额 {xc.mean() * 1200:.2f}%（t = {nw_t(xc):.2f}）；未截断时为 {(SER['V2 +去掉最清淡20%'] - make_engine(u.copy())(w_equal, 0)['gross']).mean() * 1200:.2f}%")

# ---- 逐年、回撤、持仓特征
u, sc = POOLS['V2 +去掉最清淡20%']
run = make_engine(u.copy()); ew = run(w_equal, 0)['gross']
yr = pd.DataFrame({'组合': (1 + net).groupby(net.index.year).prod() - 1, '同池平均': (1 + ew).groupby(ew.index.year).prod() - 1,
                   '大盘基准': (1 + big).groupby(big.index.year).prod() - 1}) * 100
yr['对同池'] = yr['组合'] - yr['同池平均']; yr['对大盘'] = yr['组合'] - yr['大盘基准']
log('\n===== V2 逐年 (%) ====='); log(yr.round(0).astype(int).T.to_string())
log(f'跑赢同池平均的年份 {(yr["对同池"] > 0).sum()}/{len(yr)}；跑赢大盘基准的年份 {(yr["对大盘"] > 0).sum()}/{len(yr)}')
dd = lambda s: ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min() * 100
log(f'最大回撤: 组合 {dd(net):.0f}%, 同池平均 {dd(ew):.0f}%, 大盘基准 {dd(big.reindex(net.index).dropna()):.0f}%')
log(f'年化波动: 组合 {net.std() * np.sqrt(12) * 100:.1f}%, 大盘基准 {big.std() * np.sqrt(12) * 100:.1f}%')
top = u[u.groupby('date')[sc].rank(ascending=False) <= 100]
h = top.groupby(top['date'].dt.year // 5 * 5).agg(持仓市值中位数=('mktcap', 'median'), 持仓日均成交额中位数=('adv3', 'median'), 持仓股价中位数=('prc', 'median')).round(2)
log('\n持仓特征（市值、成交额单位：百万美元）'); log(h.T.to_string())
yr.to_csv(f'out/{TAG}_yearly.csv'); net.to_csv(f'out/{TAG}_v2_net.csv')
open(f'out/log_10_{TAG}.txt', 'w').write('\n'.join(LOG))
