"""
第 8 步：复核 + 补充统计 + 图表。
  A. 用另一套更简单的代码重算"精选组合"，和回测引擎的结果逐月对比
  B. 补充统计：对比等权股票池、分时段、总分五分组的收益
  C. 四张图
"""
import pandas as pd, numpy as np, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lib import *
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)
pd.set_option('display.width', 320, 'display.max_columns', 40)

u = pd.read_parquet('out/sig.parquet')
ff = pd.read_parquet('out/ff.parquet').set_index('date')
CATS = list(json.load(open('out/cats.json')).keys())
u = u[u['date'] < '2025-12-31'].copy()
u['r'] = u['ret_fwd'].fillna(0.0)
sc = u[['n_' + c for c in CATS]].mean(axis=1)
u['score_eq'] = sc / sc.groupby(u['date']).transform('std')

# ------------------------------------------------------------ A. 独立复核
log('===== A. 独立复核 =====')
run = make_engine(u)
eng = run(mk_top('score_eq', buf=100, sec_cap=10 ** 6), 0)['gross']          # 引擎：不缓冲、不限板块、不扣成本
e = u[u['prc'] >= 5].copy()
e['rk'] = e.groupby('date')['score_eq'].rank(ascending=False, method='first')
simple = e[e['rk'] <= 100].groupby('date')['r'].mean(); simple.index = simple.index + pd.offsets.MonthEnd(1)
bsimple = (u['r'] * u['mktcap']).groupby(u['date']).sum() / u['mktcap'].groupby(u['date']).sum()
bsimple.index = bsimple.index + pd.offsets.MonthEnd(1)
beng = run(w_bench, 0)['gross']
log(f'精选组合：两套代码逐月收益的最大差异 {np.abs(eng - simple).max():.2e}，相关系数 {eng.corr(simple):.6f}')
log(f'基准：两套代码逐月收益的最大差异 {np.abs(beng - bsimple).max():.2e}')
mkt = (ff['mktrf'] + ff['rf']).reindex(beng.index)
log(f'基准 vs 公开的全市场收益：相关 {beng.corr(mkt):.4f}，年化差 {(beng - mkt).mean() * 12 * 100:.2f}%')

# ------------------------------------------------------------ B. 补充统计
R = pd.read_csv('out/portfolio_returns_holdout.csv', index_col=0, parse_dates=True)
top, B, EW, tilt = R['精选100-等权总分'], R['基准(市值加权)'], R['等权股票池'], R['倾斜-等权总分']
PER = {'设计期 1990-1999': ('1990-02-01', '1999-12-31'), '样本外 2000-2021': ('2000-01-01', '2021-12-31'),
       '留出期 2022-2025': ('2022-01-01', '2025-12-31'), '其中 2000-2010': ('2000-01-01', '2010-12-31'),
       '其中 2011-2025': ('2011-01-01', '2025-12-31'), '全程 1990-2025': ('1990-02-01', '2025-12-31')}
def nw_t(x, L=3):
    x = np.asarray(x, float); n = len(x); e_ = x - x.mean(); v = (e_ @ e_) / n
    for k in range(1, L + 1): v += 2 * (1 - k / (L + 1)) * (e_[k:] @ e_[:-k]) / n
    return x.mean() / np.sqrt(v / n)
rows = {}
for pn, (a, b) in PER.items():
    x1, x2 = (top - B).loc[a:b], (top - EW).loc[a:b]
    rows[pn] = {'精选100年化%': ((1 + top.loc[a:b]).prod() ** (12 / len(x1)) - 1) * 100,
                '基准年化%': ((1 + B.loc[a:b]).prod() ** (12 / len(x1)) - 1) * 100,
                '对市值加权基准 超额%': x1.mean() * 1200, 't值': nw_t(x1), '信息比率': x1.mean() / x1.std() * np.sqrt(12),
                '对等权股票池 超额%': x2.mean() * 1200, 't值 ': nw_t(x2), '信息比率 ': x2.mean() / x2.std() * np.sqrt(12),
                '倾斜组合 超额%': (tilt - B).loc[a:b].mean() * 1200}
T = pd.DataFrame(rows).T
log('\n===== B. 精选100 分时段（扣 10 个基点成本后）====='); log(T.round(2).to_string())
T.to_csv('out/summary_periods.csv')

u['q'] = u.groupby('date')['score_eq'].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False)) + 1
Q = u.groupby(['date', 'q'])['r'].mean().unstack(); Q.index = Q.index + pd.offsets.MonthEnd(1)
qt = pd.DataFrame({pn: Q.loc[a:b].mean() * 1200 for pn, (a, b) in list(PER.items())[:3] + [list(PER.items())[-1]]}).T
qt.columns = [f'第{i}组' for i in range(1, 6)]; qt['最高减最低'] = qt['第5组'] - qt['第1组']
log('\n总分五分组的年化收益 %（第 5 组 = 总分最高；等权，成本前）'); log(qt.round(1).to_string())
qt.to_csv('out/summary_quintiles.csv')

# ------------------------------------------------------------ C. 图表
for f in ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Noto Sans CJK SC', 'Noto Sans CJK JP', 'Arial Unicode MS']:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [f] + plt.rcParams['font.sans-serif']; break
plt.rcParams.update({'axes.unicode_minus': False, 'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb',
                     'axes.edgecolor': '#c9c8c2', 'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'text.color': '#0b0b0b', 'axes.spines.top': False, 'axes.spines.right': False,
                     'grid.color': '#e6e5df', 'grid.linewidth': 0.8, 'font.size': 10, 'axes.titlesize': 12, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'axes.axisbelow': True})
C1, C2, C3, GR = '#2a78d6', '#eb6834', '#1baf7a', '#8a897f'
shade = [('1990-02-28', '1999-12-31', '设计期'), ('2000-01-31', '2021-12-31', '样本外'), ('2022-01-31', '2025-12-31', '留出期')]

# 图 1：相对净值
fig, ax = plt.subplots(figsize=(10, 4.2))
rel1 = ((1 + top) / (1 + B)).cumprod(); rel2 = ((1 + top) / (1 + EW)).cumprod()
ax.plot(rel1.index, rel1, color=C1, lw=2, label='相对 市值加权基准'); ax.plot(rel2.index, rel2, color=C2, lw=2, label='相对 等权股票池')
ax.axhline(1, color=GR, lw=1)
for i, (a, b, n) in enumerate(shade):
    if i == 1: ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color='#000000', alpha=0.035, lw=0)
    ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, ax.get_ylim()[1], n, ha='center', va='bottom', color='#52514e', fontsize=9)
ax.text(rel1.index[-1], rel1.iloc[-1], f' {rel1.iloc[-1]:.2f}', color=C1, va='center'); ax.text(rel2.index[-1], rel2.iloc[-1], f' {rel2.iloc[-1]:.2f}', color=C2, va='center')
ax.set_title('精选 100 只组合的相对净值（扣成本后；高于 1 表示累计跑赢）', pad=18); ax.grid(axis='y'); ax.legend(frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig('out/fig1_relative.png', dpi=160); plt.close(fig)

# 图 2：各类信号的 IC
ic = pd.read_csv('out/ic_series_holdout.csv', index_col=0, parse_dates=True)
names = {'【value】': '估值', '【momentum】': '动量', '【quality】': '质量', '【earnings】': '盈利与预期', '【lowrisk】': '低风险'}
per3 = [('1990-01-01', '1999-12-31', '设计期 1990–1999', C1), ('2000-01-01', '2021-12-31', '样本外 2000–2021', C2), ('2022-01-01', '2025-12-31', '留出期 2022–2025', C3)]
comp_ic = rank_ic(u.assign(rr=u.groupby('date')['ret_fwd'].rank()), 'score_eq')
fig, ax = plt.subplots(figsize=(10, 4.2)); labels = list(names.values()) + ['总分']; xs = np.arange(len(labels))
for j, (a, b, n, c) in enumerate(per3):
    vals = [ic[k].loc[a:b].mean() for k in names] + [comp_ic.loc[a:b].mean()]
    bars = ax.bar(xs + (j - 1) * 0.27, vals, 0.25, color=c, label=n)
    for x_, v in zip(xs + (j - 1) * 0.27, vals):
        ax.text(x_, v + (0.0008 if v >= 0 else -0.0008), f'{v:.3f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8, color='#52514e')
ax.axhline(0, color=GR, lw=1); ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_ylabel('平均 IC')
ax.set_title('各类信号对下月收益的预测力（IC 越高越好；0 表示没有预测力）'); ax.grid(axis='y'); ax.set_ylim(top=0.045); ax.legend(frameon=False, ncol=3, loc='upper left')
fig.tight_layout(); fig.savefig('out/fig2_ic.png', dpi=160); plt.close(fig)

# 图 3：逐年超额
yr = ((1 + top).groupby(top.index.year).prod() - (1 + B).groupby(B.index.year).prod()) * 100
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.bar(yr.index, yr.values, color=C1, width=0.75); ax.axhline(0, color=GR, lw=1)
for y_ in [yr.idxmax(), yr.idxmin(), 2009, 2022, 2023]:
    v = yr[y_]; ax.text(y_, v + (1 if v >= 0 else -1), f'{v:+.0f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8, color='#52514e')
ax.set_ylim(yr.min() - 5, yr.max() + 5); ax.set_ylabel('百分点'); ax.set_title(f'精选 100 只组合逐年超额收益（相对市值加权基准；{int((yr > 0).sum())}/{len(yr)} 年跑赢）'); ax.grid(axis='y')
fig.tight_layout(); fig.savefig('out/fig3_yearly.png', dpi=160); plt.close(fig)

# 图 4：择时规则相对不择时的夏普差
TR = pd.read_csv('out/macro_timing_returns.csv', index_col=0, parse_dates=True).loc['2000-01-01':'2025-12-31']
base = TR['不择时(等权)']; rows = []
for n in TR.columns:
    if n == '不择时(等权)': continue
    d, lo, hi = block_boot_sharpe_diff(TR[n], base); rows.append((n, d, lo, hi))
rows = sorted(rows, key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(10, 4.2)); ys = np.arange(len(rows))
for y_, (n, d, lo, hi) in zip(ys, rows):
    ax.plot([lo, hi], [y_, y_], color=C1, lw=2, solid_capstyle='round'); ax.plot(d, y_, 'o', color=C1, ms=8, mec='#fcfcfb', mew=2)
    ax.text(hi + 0.01, y_, f'{d:+.2f}', va='center', fontsize=9, color='#52514e')
ax.axvline(0, color=GR, lw=1); ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel('夏普比率之差（择时 − 不择时），横线为 90% 置信区间')
ax.set_title('九种择时规则 vs 不择时，2000–2025（区间跨过 0 = 无法确认有用）'); ax.grid(axis='x')
fig.tight_layout(); fig.savefig('out/fig4_timing.png', dpi=160); plt.close(fig)
pd.DataFrame(rows, columns=['规则', '夏普差', '下限', '上限']).to_csv('out/macro_timing_boot_2000_2025.csv', index=False)
log('\n择时规则 2000-2025 夏普差及 90% 区间:'); log(pd.DataFrame(rows, columns=['规则', '夏普差', '下限', '上限']).round(2).to_string(index=False))
open('out/log_08.txt', 'w').write('\n'.join(LOG))
