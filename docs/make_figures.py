"""Draw the README charts from the saved result tables (light and dark variants)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'results' / 'tables'
OUT = ROOT / 'docs' / 'figures'
fam = 'Inter' if any(f.name == 'Inter' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family': fam, 'font.size': 11, 'axes.unicode_minus': False})

THEMES = {
    'light': dict(text='#191919', sub='#666666', grid='#e6e6e6', axis='#bdbdbd',
                  blue='#257de0', orange='#f47230', aqua='#00b894', red='#dc3c3d'),
    'dark':  dict(text='#efefef', sub='#9c9c9c', grid='#333333', axis='#555555',
                  blue='#338ced', orange='#e76624', aqua='#00a888', red='#eb6263'),
}

def style(ax, c):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color(c['axis'])
    ax.tick_params(colors=c['sub'], length=0, labelsize=10.5)

def base(c, figsize=(8.4, 4.6)):
    fig, ax = plt.subplots(figsize=figsize)
    style(ax, c)
    return fig, ax

def titles(fig, c, title, sub):
    fig.text(0.02, 0.955, title, fontsize=14.5, fontweight='bold', color=c['text'], ha='left', va='top')
    fig.text(0.02, 0.885, sub, fontsize=10.5, color=c['sub'], ha='left', va='top')

def save(fig, name, mode):
    fig.savefig(OUT / f'{name}_{mode}.png', dpi=200, transparent=True)
    plt.close(fig)

def draw_ic(ax, c):
    d = pd.read_csv(T / 'ic_by_universe.csv'); d = d[d['period'] == 'oos'].reset_index(drop=True)
    labs = ['Large\ntop 1,000', 'Mid\n1,001–2,000', 'Small\n2,001–3,000', 'Micro\n3,001–4,000']
    ax.bar(range(4), d['ic'], width=0.52, color=c['blue'], zorder=3)
    for i, r in d.iterrows():
        ax.text(i, r['ic'] + 0.003, f"{r['ic']:.3f}", ha='center', va='bottom', fontsize=12.5, fontweight='bold', color=c['text'])
        ax.text(i, r['ic'] + 0.0105, f"t = {r['t']:.1f}", ha='center', va='bottom', fontsize=10, color=c['sub'])
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, color=c['text'])
    ax.set_ylim(0, 0.125); ax.set_yticks([0, 0.025, 0.05, 0.075, 0.10])
    ax.yaxis.grid(True, color=c['grid'], linewidth=0.8, zorder=0); ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)

def draw_growth(ax, c, legend=True, pad=128):
    s = pd.read_csv(T / 'small_cap_monthly_returns.csv', index_col=0, parse_dates=True)
    w = (1 + s).cumprod(); ann = (w.iloc[-1] ** (12 / len(w)) - 1) * 100
    start = pd.DataFrame(1.0, index=[w.index[0] - pd.offsets.MonthEnd(1)], columns=w.columns)
    w = pd.concat([start, w])
    spec = [('small_top100_net', 'Top-100 portfolio, net of costs', c['blue'], 2.2),
            ('small_universe_ew', 'Small-cap universe, equal-weighted', c['orange'], 1.8),
            ('large_cap_benchmark', 'Large-cap benchmark, cap-weighted', c['aqua'], 1.8)]
    for k, lab, col, lw in spec:
        ax.plot(w.index, w[k], color=col, linewidth=lw, zorder=3, solid_capstyle='round')
    ax.set_yscale('log'); ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(['$1', '$3', '$10', '$30', '$100', '$300'])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.grid(True, color=c['grid'], linewidth=0.8, zorder=0)
    ax.set_xlim(w.index[0], w.index[-1] + pd.DateOffset(months=pad)); ax.set_ylim(0.7, 1100)
    ax.set_xticks(pd.to_datetime([f'{y}-01-01' for y in (1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025)]))
    ax.set_xticklabels(['1990', '1995', '2000', '2005', '2010', '2015', '2020', '2025'])
    ax.spines['left'].set_visible(False)
    ypos = {k: w[k].iloc[-1] for k, *_ in spec}
    ypos['small_universe_ew'] = ypos['small_universe_ew'] * 0.62      # keep the two lower labels apart
    ypos['large_cap_benchmark'] = ypos['large_cap_benchmark'] * 1.25
    for k, lab, col, lw in spec:
        x = w.index[-1] + pd.DateOffset(months=5)
        ax.plot([w.index[-1]], [w[k].iloc[-1]], 'o', color=col, markersize=5, zorder=4)
        ax.text(x, ypos[k], lab.split(',')[0], color=c['text'], fontsize=10.5, fontweight='bold', va='bottom', ha='left')
        ax.text(x, ypos[k], f"{ann[k]:.1f}% a year", color=c['sub'], fontsize=10, va='top', ha='left')
    if legend:
        ax.legend(handles=[matplotlib.lines.Line2D([], [], color=col, lw=2.2, label=lab) for _, lab, col, _ in spec],
                  loc='upper left', frameon=False, fontsize=10, labelcolor=c['text'], handlelength=1.6, borderaxespad=0.2)

def fig_cost(mode, c):
    sp = pd.read_csv(T / 'summary_periods.csv'); sm = pd.read_csv(T / 'small_check.csv'); mi = pd.read_csv(T / 'micro5_check.csv')
    big = sp[sp.iloc[:, 0].str.contains('1990-2025')].iloc[0]
    s2 = sm[sm['版本'].str.startswith('V2') & (sm['时段'] == '全程')].iloc[0]
    m2 = mi[mi['版本'].str.startswith('V2') & (mi['时段'] == '全程')].iloc[0]
    rows = [('Large caps · 10 bp', big['对等权股票池 超额%'], big['t值 ']),
            ('Small caps · 30–100 bp', s2['超额%(分期成本)'], s2['t']),
            ('Small caps · 100 bp flat', s2['超额%(成本100bp)'], s2['t ']),
            ('Micro caps · 30–100 bp', m2['超额%(分期成本)'], m2['t']),
            ('Micro caps · 300 bp flat', m2['超额%(成本300bp)'], m2['t '])]
    fig, ax = base(c, figsize=(8.4, 4.3))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, t) in zip(y, rows):
        ax.barh(yi, v, height=0.5, color=c['blue'] if v >= 0 else c['red'], zorder=3)
        pos = v >= 0
        ax.text(v + (0.25 if pos else -0.25), yi, f"{abs(v):.1f}%".join(['+' if pos else '\u2212', '']), va='center',
                ha='left' if pos else 'right', fontsize=12, fontweight='bold', color=c['text'])
        ax.text(v + (2.6 if pos else -2.6), yi, f"t = {t:.1f}".replace('-', '\u2212'), va='center',
                ha='left' if pos else 'right', fontsize=10, color=c['sub'])
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], color=c['text'], fontsize=11)
    ax.axvline(0, color=c['axis'], linewidth=1, zorder=2)
    ax.set_xlim(-11.5, 13.5); ax.set_xticks([-10, -5, 0, 5, 10]); ax.set_xticklabels(['−10%', '−5%', '0', '+5%', '+10%'])
    ax.xaxis.grid(True, color=c['grid'], linewidth=0.8, zorder=0)
    for s in ('left', 'bottom'): ax.spines[s].set_visible(False)
    titles(fig, c, 'Statistical alpha is not tradable alpha',
           'Annualised return of the top-100 portfolio over its equal-weighted universe, net of one-way costs · 1990–2025')
    fig.subplots_adjust(left=0.245, right=0.98, top=0.76, bottom=0.1)
    save(fig, 'net_excess_by_cost', mode)

def fig_hero(mode, c):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw=dict(width_ratios=[1, 1.18]))
    for ax in (a1, a2): style(ax, c)
    draw_ic(a1, c); draw_growth(a2, c, pad=172)
    for x, t, sub in [(0.012, 'Signal strength by market-cap rank', 'Composite rank IC, out-of-sample 2000–2021'),
                      (0.478, 'Small-cap top-100 portfolio, net of costs', 'Growth of $1, log scale, 1990–2025')]:
        fig.text(x, 0.955, t, fontsize=14, fontweight='bold', color=c['text'], ha='left', va='top')
        fig.text(x, 0.885, sub, fontsize=10.5, color=c['sub'], ha='left', va='top')
    fig.subplots_adjust(left=0.045, right=0.99, top=0.79, bottom=0.13, wspace=0.13)
    save(fig, 'hero', mode)

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, c in THEMES.items():
        fig_hero(mode, c); fig_cost(mode, c)
    print('figures written to', OUT)
