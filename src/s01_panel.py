"""
第 1 步：把原始表合并成"股票 x 月"面板。
输出 out/panel.parquet：全部美国普通股，1985-01 至 2025-12，每行一只股票的一个月。
"""
import pandas as pd, numpy as np, gc

D = 'data/'
ns = lambda s: pd.to_datetime(s).astype('datetime64[ns]')
me = lambda s: ns(pd.to_datetime(s) + pd.offsets.MonthEnd(0))
FAR = pd.Timestamp('2099-12-31')
f64 = lambda s: pd.to_numeric(s, errors='coerce').astype('float64')
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)

# ------------------------------------------------------------------ 1. 股价
msf = pd.read_parquet(D + 'msf.parquet')
p = pd.DataFrame({'permno': msf['permno'].astype('int64'), 'date': me(msf['date']),
                  'ret': f64(msf['ret']), 'prc': f64(msf['prc']).abs(), 'shrout': f64(msf['shrout']),
                  'vol': f64(msf['vol']), 'siccd': f64(msf['siccd']), 'exch': msf['primaryexch'].astype(str)})
p['mktcap'] = p['prc'] * p['shrout'] / 1000.0            # 百万美元
n0 = len(p)
p = p[p['mktcap'] > 0].drop_duplicates(['permno', 'date']).sort_values(['permno', 'date']).reset_index(drop=True)
log(f'[股价] {n0:,} 行 -> 去掉无市值后 {len(p):,} 行, {p.permno.nunique():,} 只, {p.date.min().date()} ~ {p.date.max().date()}')

del msf; gc.collect()
# ---- 退市修正：经营失败类退市(500-599)，最后一条记录的收益未反映退市损失的，叠加旧版退市收益
dl = pd.read_parquet(D + 'dl.parquet')
dl = pd.DataFrame({'permno': dl['permno'].astype('int64'), 'date': me(dl['dlstdt']),
                   'dlret': f64(dl['dlret']), 'dlstcd': f64(dl['dlstcd'])})
d5 = dl[dl['dlstcd'].between(500, 599) & dl['dlret'].notna()].drop_duplicates(['permno', 'date'])
p = p.merge(d5[['permno', 'date', 'dlret']], on=['permno', 'date'], how='left')
is_last = p['date'].eq(p.groupby('permno')['date'].transform('max'))
fix = is_last & p['dlret'].notna() & ((p['ret'].fillna(0) - p['dlret']) > 0.10)
p['ret_raw'] = p['ret']
p.loc[fix, 'ret'] = (1 + p.loc[fix, 'ret'].fillna(0)) * (1 + p.loc[fix, 'dlret']) - 1
p['delist_fix'] = fix
p = p.drop(columns='dlret')
log(f'[退市修正] {int(fix.sum())} 只; 修正前中位数 {p.loc[fix, "ret_raw"].median():.3f} -> 修正后 {p.loc[fix, "ret"].median():.3f}')

# ---- 累计拆股系数
adj = pd.read_parquet(D + 'adj.parquet')
adj = pd.DataFrame({'permno': adj['permno'].astype('int64'), 'date': me(adj['date']), 'cfac': f64(adj['cfacshr'])})
p = p.merge(adj.drop_duplicates(['permno', 'date']), on=['permno', 'date'], how='left')
p['cfac'] = p.groupby('permno')['cfac'].ffill()           # 退市月等个别缺失，沿用上月
p.loc[p['cfac'] <= 0, 'cfac'] = np.nan
log(f'[拆股系数] 缺失比例 {p.cfac.isna().mean():.4f}')

del adj; gc.collect()
# ------------------------------------------------------------------ 2. gvkey（区间匹配）
link = pd.read_parquet(D + 'link.parquet').dropna(subset=['permno', 'linkdt'])
link = pd.DataFrame({'permno': link['permno'].astype('int64'), 'gvkey': link['gvkey'].astype(str),
                     'linkdt': ns(link['linkdt']), 'linkenddt': ns(link['linkenddt'].fillna(FAR)),
                     'prio': (link['linkprim'].astype(str) == 'P').astype(int)})
m = p[['permno', 'date']].merge(link, on='permno')
m = m[(m['date'] >= m['linkdt']) & (m['date'] <= m['linkenddt'])]
m = m.sort_values(['permno', 'date', 'prio', 'linkdt']).drop_duplicates(['permno', 'date'], keep='last')
p = p.merge(m[['permno', 'date', 'gvkey']], on=['permno', 'date'], how='left')
# 同一 gvkey 同月对应多个 permno（多类股票）：只给市值最大的那只挂财报，避免重复
dupg = p['gvkey'].notna() & p.duplicated(['gvkey', 'date'], keep=False)
log(f'[gvkey] 覆盖 {p.gvkey.notna().mean():.3f}; 同月同公司多只股票的行 {int(dupg.sum())}')

del m, link; gc.collect()
# ------------------------------------------------------------------ 3. GICS（区间匹配 + 回填 + SIC 兜底）
g = pd.read_parquet(D + 'gics.parquet')
g = pd.DataFrame({'gvkey': g['gvkey'].astype(str), 'indfrom': ns(g['indfrom']), 'indthru': ns(g['indthru'].fillna(FAR)),
                  'gsector': g['gsector'].astype(str), 'ggroup': g['ggroup'].astype(str)})
g = g[g['gsector'].str.len() == 2]
m = p.loc[p['gvkey'].notna(), ['permno', 'date', 'gvkey']].merge(g, on='gvkey')
m = m[(m['date'] >= m['indfrom']) & (m['date'] <= m['indthru'])].sort_values(['permno', 'date', 'indfrom'])
m = m.drop_duplicates(['permno', 'date'], keep='last')
p = p.merge(m[['permno', 'date', 'gsector', 'ggroup']], on=['permno', 'date'], how='left')
p['gics_src'] = np.where(p['gsector'].notna(), 'hist', None)
first = g.sort_values('indfrom').groupby('gvkey')[['gsector', 'ggroup']].first()
miss = p['gsector'].isna() & p['gvkey'].isin(first.index)
for c in ['gsector', 'ggroup']:
    p.loc[miss, c] = p.loc[miss, 'gvkey'].map(first[c])
p.loc[miss, 'gics_src'] = 'backfill'
# SIC 兜底：用有真实 GICS 的股票学出 "SIC 两位码 -> 最常见行业组"
p['sic2'] = (p['siccd'] // 100)
mp = p[p['gics_src'] == 'hist'].groupby('sic2')['ggroup'].agg(lambda s: s.value_counts().index[0])
miss = p['gsector'].isna() & p['sic2'].isin(mp.index)
p.loc[miss, 'ggroup'] = p.loc[miss, 'sic2'].map(mp)
p.loc[miss, 'gsector'] = p.loc[miss, 'ggroup'].str[:2]
p.loc[miss, 'gics_src'] = 'sic'
p['gsector'] = p['gsector'].fillna('00'); p['ggroup'] = p['ggroup'].fillna('0000'); p['gics_src'] = p['gics_src'].fillna('none')
log('[行业] 来源占比', p['gics_src'].value_counts(normalize=True).round(3).to_dict())

del m, g, first, mp; gc.collect()
# ------------------------------------------------------------------ 4. 年报账面价值（财年结束 6 个月后可用）
fa = pd.read_parquet(D + 'funda.parquet')
fa = fa[fa['at'].notna()].copy()                           # 删掉无数据的占位行
for c in ['at', 'lt', 'seq', 'ceq', 'pstk', 'pstkrv', 'pstkl', 'txditc']:
    fa[c] = f64(fa[c])
fa['gvkey'] = fa['gvkey'].astype(str); fa['datadate'] = ns(fa['datadate'])
fa = fa.sort_values(['gvkey', 'datadate']).drop_duplicates(['gvkey', 'fyear'], keep='last')
be = fa['seq'].fillna(fa['ceq'] + fa['pstk'].fillna(0)).fillna(fa['at'] - fa['lt'])
pref = fa['pstkrv'].fillna(fa['pstkl']).fillna(fa['pstk']).fillna(0)
fa['be'] = be + fa['txditc'].fillna(0) - pref
fa.loc[fa['be'] <= 0, 'be'] = np.nan
fa['be_avail'] = me(fa['datadate'] + pd.DateOffset(months=6))
fa = fa.sort_values(['gvkey', 'datadate']).drop_duplicates(['gvkey', 'be_avail'], keep='last')
fa = fa.rename(columns={'datadate': 'be_datadate'})
has = p['gvkey'].notna()
pa = pd.merge_asof(p.loc[has, ['permno', 'date', 'gvkey']].sort_values('date'),
                   fa[['gvkey', 'be_avail', 'be', 'be_datadate']].sort_values('be_avail'),
                   left_on='date', right_on='be_avail', by='gvkey', direction='backward',
                   tolerance=pd.Timedelta(days=550))
p = p.merge(pa[['permno', 'date', 'be', 'be_datadate']], on=['permno', 'date'], how='left')
assert ((p['date'] - p['be_datadate']).dt.days.dropna() >= 180).all(), '年报前视'

comp_first = fa.groupby('gvkey')['be_datadate'].min()               # 每家公司在财报库里最早的一期
p['comp_m'] = ((p['date'].dt.year - p['gvkey'].map(comp_first).dt.year) * 12
               + (p['date'].dt.month - p['gvkey'].map(comp_first).dt.month))   # 已被收录多少个月（防"回填"偏差用）
del fa, pa, be, pref; gc.collect()
# ------------------------------------------------------------------ 5. 季报（公告日次日起可用）
q = pd.read_parquet(D + 'fundq.parquet')
for c in ['saleq', 'cogsq', 'ibq', 'atq', 'epspxq', 'ajexq']:
    q[c] = f64(q[c])
q['gvkey'] = q['gvkey'].astype(str); q['datadate'] = ns(q['datadate']); q['rdq'] = ns(q['rdq'])
q = q[q[['saleq', 'ibq', 'atq', 'epspxq']].notna().any(axis=1) & q['fyearq'].notna() & q['fqtr'].notna()].copy()
q['qi'] = (f64(q['fyearq']) * 4 + f64(q['fqtr'])).astype('int64')
q = q.sort_values(['gvkey', 'datadate', 'qi']).drop_duplicates(['gvkey', 'datadate'], keep='last')
q = q.drop_duplicates(['gvkey', 'qi'], keep='last')
lagdays = (q['rdq'] - q['datadate']).dt.days
ok = lagdays.between(1, 180)
q['q_avail'] = ns(np.where(ok, q['rdq'] + pd.Timedelta(days=1), q['datadate'] + pd.Timedelta(days=91)))
log(f'[季报] {len(q):,} 行; 公告日有效 {ok.mean():.3f}; 公告滞后中位数 {lagdays[ok].median():.0f} 天')
q['eps_adj'] = np.where(q['ajexq'] > 0, q['epspxq'] / q['ajexq'], np.nan)       # 换算到同一股数口径

base = q[['gvkey', 'qi', 'saleq', 'cogsq', 'ibq', 'atq', 'eps_adj']]
def lag(k, cols):
    t = base[['gvkey', 'qi'] + cols].copy(); t['qi'] = t['qi'] + k
    return t.rename(columns={c: f'{c}_l{k}' for c in cols})
for k in [1, 2, 3]:
    q = q.merge(lag(k, ['saleq', 'cogsq', 'ibq']), on=['gvkey', 'qi'], how='left')
q = q.merge(lag(4, ['saleq', 'cogsq', 'atq', 'eps_adj']), on=['gvkey', 'qi'], how='left')
q = q.merge(lag(5, ['saleq']), on=['gvkey', 'qi'], how='left')
ttm = lambda c: q[c] + q[f'{c}_l1'] + q[f'{c}_l2'] + q[f'{c}_l3']             # 最近四个季度合计，缺一即为空
q['sale_ttm'] = ttm('saleq'); q['cogs_ttm'] = ttm('cogsq'); q['ib_ttm'] = ttm('ibq')
pos = lambda s: s.where(s > 0)
q['gpa'] = (q['sale_ttm'] - q['cogs_ttm']) / pos(q['atq'])                     # 毛利 / 总资产
q['roa'] = q['ib_ttm'] / pos(q['atq'])
q['ag'] = q['atq'] / pos(q['atq_l4']) - 1                                      # 资产增长
q['sg'] = q['saleq'] / pos(q['saleq_l4']) - 1                                  # 收入同比
q['sg_acc'] = q['sg'] - (q['saleq_l1'] / pos(q['saleq_l5']) - 1)               # 收入增速的变化
gm = (q['saleq'] - q['cogsq']) / pos(q['saleq']); gm4 = (q['saleq_l4'] - q['cogsq_l4']) / pos(q['saleq_l4'])
q['dgm'] = gm - gm4                                                            # 毛利率同比变化
q['d4'] = q['eps_adj'] - q['eps_adj_l4']                                       # 每股收益同比变化（已调拆股）
q = q.sort_values(['gvkey', 'qi'])
sd = q.groupby('gvkey')['d4'].transform(lambda s: s.rolling(8, min_periods=6).std())
q['sue'] = (q['d4'] / sd.where(sd > 0)).clip(-10, 10)                          # 标准化盈利意外
q = q.rename(columns={'datadate': 'q_datadate'})
qcols = ['q_datadate', 'sale_ttm', 'ib_ttm', 'gpa', 'roa', 'ag', 'sg', 'sg_acc', 'dgm', 'sue']
qa = pd.merge_asof(p.loc[has, ['permno', 'date', 'gvkey']].sort_values('date'),
                   q[['gvkey', 'q_avail'] + qcols].sort_values('q_avail'),
                   left_on='date', right_on='q_avail', by='gvkey', direction='backward',
                   tolerance=pd.Timedelta(days=200))
p = p.merge(qa[['permno', 'date', 'q_avail'] + qcols], on=['permno', 'date'], how='left')
assert (p['q_avail'].dropna() <= p.loc[p['q_avail'].notna(), 'date']).all(), '季报前视'
assert ((p['date'] - p['q_datadate']).dt.days.dropna() > 0).all()

# 同月同公司多只股票：财报只留给市值最大的一只
fcols = ['be'] + qcols
rk = p.groupby(['gvkey', 'date'])['mktcap'].rank(ascending=False, method='first')
p.loc[p['gvkey'].notna() & (rk > 1), fcols] = np.nan

del q, qa, base, sd, gm, gm4, rk; gc.collect()
# ------------------------------------------------------------------ 6. 分析师预期
a = pd.read_parquet(D + 'ibes.parquet'); u = pd.read_parquet(D + 'ibes_unadj.parquet')
key = ['ticker', 'statpers', 'fpi', 'fpedats']
for t in (a, u):
    t['ticker'] = t['ticker'].astype(str); t['fpi'] = t['fpi'].astype(str)
    t['statpers'] = ns(t['statpers']); t['fpedats'] = ns(t['fpedats'])
a = a.drop_duplicates(key); u = u.drop_duplicates(key).rename(columns={'meanest': 'est_raw'})
ib = a.merge(u[key + ['est_raw']], on=key, how='left')
for c in ['meanest', 'numest', 'numup', 'numdown', 'est_raw']:
    ib[c] = f64(ib[c])
il = pd.read_parquet(D + 'iblink.parquet')
il = il[il['permno'].notna() & (f64(il['score']) <= 2)]
il = pd.DataFrame({'ticker': il['ticker'].astype(str), 'permno': il['permno'].astype('int64'),
                   'sdate': ns(il['sdate']), 'edate': ns(il['edate'].fillna(FAR)), 'score': f64(il['score'])})
ib = ib.merge(il, on='ticker')
ib = ib[(ib['statpers'] >= ib['sdate']) & (ib['statpers'] <= ib['edate'])]
ib['date'] = me(ib['statpers'])
ib = ib.sort_values(['permno', 'date', 'fpi', 'score', 'statpers', 'fpedats'], ascending=[1, 1, 1, 1, 0, 1])
ib = ib.drop_duplicates(['permno', 'date', 'fpi'], keep='first')
log(f'[预期] 对到股票后 {len(ib):,} 行; 原始版缺失 {ib.est_raw.isna().mean():.4f}')
f1 = ib[ib['fpi'] == '1'][['permno', 'date', 'statpers', 'fpedats', 'est_raw', 'numest', 'numup', 'numdown']] \
        .rename(columns={'fpedats': 'fpe1', 'est_raw': 'est1'})
f2 = ib[ib['fpi'] == '2'][['permno', 'date', 'fpedats', 'est_raw']].rename(columns={'fpedats': 'fpe2', 'est_raw': 'est2'})
p = p.merge(f1, on=['permno', 'date'], how='left').merge(f2, on=['permno', 'date'], how='left')
assert (p['statpers'].dropna() <= p.loc[p['statpers'].notna(), 'date']).all(), '预期前视'

del a, u, ib, il, f1, f2; gc.collect()
# ------------------------------------------------------------------ 7. 无风险利率、下月收益、股票池
ff = pd.read_parquet(D + 'ff.parquet'); ff['date'] = me(ff['date'])
for c in ['mktrf', 'smb', 'hml', 'umd', 'rf']:
    ff[c] = f64(ff[c])
p = p.merge(ff[['date', 'rf', 'mktrf']], on='date', how='left')
p = p.sort_values(['permno', 'date']).reset_index(drop=True)
gp = p.groupby('permno')
nxt_date = gp['date'].shift(-1); nxt_ret = gp['ret'].shift(-1)
p['ret_fwd'] = nxt_ret.where(nxt_date.eq(p['date'] + pd.offsets.MonthEnd(1)))
last_month = p['date'].max()
# 当月内已经退市的股票（最后一条记录且当月有退市事件）：月末已不可买，不进股票池
dlm = dl[['permno', 'date']].drop_duplicates().assign(dl_here=True)
p = p.merge(dlm, on=['permno', 'date'], how='left')
is_last = p['date'].eq(p.groupby('permno')['date'].transform('max')) & (p['date'] < last_month)
p['gone'] = is_last & (p['dl_here'].fillna(False).astype(bool) | (p['date'] > dl['date'].max()))
p = p.drop(columns='dl_here')
p['rk'] = p['mktcap'].where(~p['gone']).groupby(p['date']).rank(ascending=False, method='first')
p['in_univ'] = p['rk'] <= 1000
log(f'[已退市不可买] {int(p.gone.sum())} 行被排除出股票池')
u_ = p[p['in_univ'] & (p['date'] < last_month) & (p['date'] >= '1990-01-01')]
log(f'[下月收益] 股票池内缺失 {u_.ret_fwd.isna().sum()} / {len(u_):,} = {u_.ret_fwd.isna().mean():.5f}')

# 流动性：过去三个月的日均成交额（百万美元）。纳斯达克早年的成交量有重复计算，按通行做法折算
nasdaq_adj = np.where(p['exch'] == 'Q', np.where(p['date'] < '2001-02-01', 2.0, np.where(p['date'] < '2002-01-01', 1.8,
                      np.where(p['date'] < '2004-01-01', 1.6, 1.0))), 1.0)
p['dvol'] = p['vol'] / nasdaq_adj * p['prc'] / 1e6 / 21
p['adv3'] = p.groupby('permno')['dvol'].transform(lambda x: x.rolling(3, min_periods=2).mean())
p.to_parquet('out/panel.parquet')
ff.to_parquet('out/ff.parquet')

# ------------------------------------------------------------------ 覆盖率报告
u_ = p[p['in_univ'] & (p['date'] >= '1990-01-01')].copy()
log(f'[面板] 全部 {len(p):,} 行; 股票池 {len(u_):,} 行, {u_.date.nunique()} 个月')
u_['dec'] = (u_['date'].dt.year // 5 * 5).astype(str)
cov = u_.groupby('dec').agg(gvkey=('gvkey', lambda s: s.notna().mean()),
                            真实行业=('gics_src', lambda s: (s == 'hist').mean()),
                            回填行业=('gics_src', lambda s: (s == 'backfill').mean()),
                            SIC行业=('gics_src', lambda s: (s == 'sic').mean()),
                            账面价值=('be', lambda s: s.notna().mean()),
                            季报=('gpa', lambda s: s.notna().mean()),
                            盈利意外=('sue', lambda s: s.notna().mean()),
                            预期=('est1', lambda s: s.notna().mean()),
                            最小市值=('mktcap', 'min')).round(3)
log(cov.to_string())
open('out/log_01.txt', 'w').write('\n'.join(LOG))
