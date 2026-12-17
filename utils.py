"""Particle sampling and monthly Japan–US inputs for the revised manuscript."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from numba import njit
from pandas.tseries.offsets import MonthEnd

DATA = Path(__file__).resolve().parent / 'data_2'


def get_multivariate_normal_sample(RANDOM_SEED: int, dim: int, dist_mean: np.ndarray, dist_cov: np.ndarray, size: int=1) -> np.ndarray:
    """Get a sample from a multivariate normal distribution."""
    np.random.seed(RANDOM_SEED)
    dist = np.random.multivariate_normal(dist_mean, dist_cov, size).astype(np.float32)
    if size == 1:
        return dist.reshape(dim, size)
    elif size > 1:
        return dist.reshape(size, dim)
    else:
        raise ValueError("size must be a positive integer.")


@njit
def calculate_alpha(beta: float, t) -> float:
    """Calculate alpha from beta."""
    return np.exp(-beta*t)


@njit
def residual_systematic_resampler(Np: int, weight: np.ndarray, RANDOM_SEED: int):
    """
    Residual systematic resampler.
    :param Np: The number of particles.
    :param weight: The weights of particles.
    """
    np.random.seed(RANDOM_SEED)
    res = [0 for _ in range(Np)]
    u = np.random.rand() / Np
    for p in range(Np):
        res[p] = np.floor((weight[p] - u) * Np) + 1
        u += res[p] / Np - weight[p]
    return res


def _month_end(data):
    data = data.copy()
    data.columns = ['date', 'value']
    data['date'] = pd.to_datetime(data['date'])
    return data.set_index('date').resample('ME').last().reset_index()


def load_tp_10_df():
    return _month_end(pd.read_excel(DATA / 'TOPIX.xlsx', sheet_name='Sheet2', header=1))


def load_sp_10_df():
    return _month_end(pd.read_csv(DATA / 'sp.csv'))


def load_jp_rate_10_df():
    return _month_end(pd.read_csv(DATA / 'rate.csv')[['date', 'MUTSCALM Index']])


def load_us_rate_10_df():
    return _month_end(pd.read_csv(DATA / 'rate.csv')[['date', 'FEDL01   Index']])


def load_fx_10_df():
    return _month_end(pd.read_csv(DATA / 'usdjpy_data.csv'))


def _load_expected_inflation_df(country, refresh=False):
    """Read survey-month medians. Only an explicit refresh downloads new data."""
    cache = DATA / f'{country}_expected_inflation.csv'
    if not refresh:
        return pd.read_csv(cache, parse_dates=['date'])

    urls = {
        'jp': 'https://www.boj.or.jp/research/o_survey/survey04.csv',
        'us': 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=MICH',
    }
    # Propagate download errors to avoid silently replacing survey data.
    with urlopen(urls[country], timeout=30) as response:
        content = BytesIO(response.read())
    if country == 'jp':
        raw = pd.read_csv(content, encoding='cp932', header=None, dtype=str)
        # Locate the numeric one-year inflation question and its median column.
        section = raw.iloc[0].eq('1年後の物価の予想（数値）')
        start = section[section].index[0]
        if '中央値' not in raw.iloc[4, start + 1]:
            raise ValueError('Unexpected Bank of Japan survey format')
        dates = pd.to_datetime(raw.iloc[:, 0], format='%Y年%m月', errors='coerce')
        rates = pd.to_numeric(raw.iloc[:, start + 1], errors='coerce')
    else:
        raw = pd.read_csv(content)
        dates = pd.to_datetime(raw['observation_date'])
        rates = pd.to_numeric(raw['MICH'], errors='coerce')
    df = pd.DataFrame({
        'date': dates + MonthEnd(0),
        'expected_inflation_rate': rates / 100,
    }).dropna().sort_values('date').reset_index(drop=True)
    if df.empty or df['date'].duplicated().any():
        raise ValueError(f'{country}: empty survey or duplicate survey months')
    df.to_csv(cache, index=False)
    return df


def _add_expected_inflation(df, country, refresh=False):
    expected = _load_expected_inflation_df(country, refresh).set_index('date')
    if country == 'jp':
        # Apply each quarterly survey in its own month and the next two months.
        months = pd.date_range(expected.index.min(), expected.index.max() + MonthEnd(2), freq='ME')
        expected = expected.reindex(months).ffill(limit=2)
    result = df.join(expected, on='date')
    if country == 'jp':
        # The historical fallback uses current monthly CPI growth without annualizing.
        result['expected_inflation_rate'] = result['expected_inflation_rate'].fillna(result['inflation_rate'])
    # For reference only. The real rates below use the unconverted series.
    result['expected_inflation_rate_monthly'] = (1 + result['expected_inflation_rate']) ** (1 / 12) - 1
    return result


def load_jp_cpi_10_df(*, refresh_expectations=False):
    """National all-items CPI and the one-year Bank of Japan survey median."""
    df = pd.read_excel(DATA / 'jp_cpi.xlsx', header=7)[['Unnamed: 1', 'Unnamed: 12']].dropna()
    df.columns = ['date', 'cpi']
    df['date'] = pd.to_datetime(df['date'].astype(int).astype(str), format='%Y%m') + MonthEnd(0)
    # Preserve Excel scalar types for January CPI rebasing and the filter's arithmetic.
    df['inflation_rate'] = df['cpi'].astype(float).pct_change(fill_method=None)
    return _add_expected_inflation(df.reset_index(drop=True), 'jp', refresh_expectations)


def load_us_cpi_10_df(*, refresh_expectations=False):
    """CPIAUCSL and the University of Michigan one-year survey median."""
    df = pd.read_csv(DATA / 'cpi_data.csv')
    df.columns = ['date', 'cpi']
    df['date'] = pd.to_datetime(df['date']) + MonthEnd(0)
    df['inflation_rate'] = df['cpi'].astype(float).pct_change(fill_method=None)
    df.loc[0, 'inflation_rate'] = 0
    return _add_expected_inflation(df, 'us', refresh_expectations)


def load_dfs_11(*, cpi_base_month=None):
    """Build real equity, rate and FX observations, then scale each to [0, 2].

    The measurement sample runs from January 2000 through June 2026.
    Set cpi_base_month='2000-01' to express both CPIs relative to January 2000.
    """
    jp_cpi_df = load_jp_cpi_10_df()
    us_cpi_df = load_us_cpi_10_df()

    if cpi_base_month is not None:
        base_date = pd.Period(cpi_base_month, freq='M').to_timestamp('M')
        for country, cpi_df in (('JP', jp_cpi_df), ('US', us_cpi_df)):
            base = cpi_df.loc[cpi_df['date'].eq(base_date), 'cpi']
            if len(base) != 1 or pd.isna(base.iloc[0]) or not np.isfinite(base.iloc[0]) or base.iloc[0] <= 0:
                raise ValueError(f'{country}: invalid CPI for base month {base_date:%Y-%m}')
            cpi_df['cpi'] = cpi_df['cpi'] / base.iloc[0]

    tp = load_tp_10_df().merge(jp_cpi_df, on='date', how='left')
    sp = load_sp_10_df().merge(us_cpi_df, on='date', how='left')
    jp = load_jp_rate_10_df().merge(jp_cpi_df, on='date', how='left')
    us = load_us_rate_10_df().merge(us_cpi_df, on='date', how='left')
    fx = load_fx_10_df()
    for country, prices in [('jp', jp_cpi_df), ('us', us_cpi_df)]:
        fx = fx.merge(prices[['date', 'cpi']], on='date', how='left')
        fx = fx.rename(columns={'cpi': country + '_cpi'})
    tp['_value'] = tp['value'] / tp['cpi']
    sp['_value'] = sp['value'] / sp['cpi']
    for rates in (jp, us):
        rates['_value'] = rates['value'] / 100 - rates['expected_inflation_rate']
    fx['_value'] = fx['value'] * fx['us_cpi'] / fx['jp_cpi']

    frames = []
    for raw in (tp, sp, jp, us, fx):
        frame = raw.loc[raw.date.between('2000-01-31', '2026-06-30')].reset_index(drop=True)
        values = frame['_value']
        if not np.isfinite(values.to_numpy(dtype=float)).all() or values.max() == values.min():
            raise ValueError('Missing or constant real observations')
        frame['scaled_value'] = (values - values.min()) / (values.max() - values.min()) * 2
        frames.append(frame)
    if not all(frame.date.equals(frames[0].date) for frame in frames):
        raise ValueError('Inconsistent month-end observations')
    return tuple(frames)
