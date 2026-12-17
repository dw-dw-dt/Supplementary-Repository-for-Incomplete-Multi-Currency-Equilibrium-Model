"""Euro area and United States. Inputs, search space and particle filter for Figs 11–15."""
from pathlib import Path
import math

import numpy as np
import pandas as pd

from particle_filter import ParticleFilter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data_ea_us/ea_us_monthly_panel.csv'
MODEL_COLUMNS = ['eurostoxx50_real', 'sp500_real', 'ea_real_rate', 'us_real_rate', 'real_fx_eur_per_usd']
SEARCH_SPACE = {
    **{f'sigma_y{i}_coef': [.1, .5, 1] for i in range(1, 5)},
    **{f'mu_y{i}': [.1, .5, 1] for i in range(1, 5)},
    'mu_delta_d': [.1, .5, 1], 'mu_delta_f': [.1, .5, 1],
    **{f'{prefix}_{i}': [-1, -.5, 0, .5, 1]
       for prefix in ['d', 'f'] for i in range(1, 5)},
    **{f'{prefix}_{i}': [0, .5, 1]
       for prefix in ['ad', 'bd', 'af', 'bf'] for i in range(1, 5)},
}


def load_frames(path=DATA):
    panel = pd.read_csv(path, parse_dates=['date'])
    dates = pd.date_range(panel.date.min(), panel.date.max(), freq='ME')
    if not panel.date.reset_index(drop=True).equals(pd.Series(dates, name='date')):
        raise ValueError('Model requires consecutive month-end observations')
    if not np.isfinite(panel[MODEL_COLUMNS].to_numpy()).all():
        raise ValueError('Non-finite observations')
    frames = []
    for col in MODEL_COLUMNS:
        frame = panel[['date', col]].rename(columns={col: '_value'}).copy()
        spread = frame._value.max() - frame._value.min()
        if spread <= 0:
            raise ValueError(f'Constant observation: {col}')
        # The search and replay both use the full sample for scaling.
        frame['scaled_value'] = 2 * (frame._value - frame._value.min()) / spread
        frames.append(frame)
    return tuple(frames)


def make_filter(params, frames, particles=1000):
    n = len(frames[0])
    horizon = math.ceil(n / 12) + 5
    config = dict(
        NUM_OF_COUNTRY=2, NUM_OF_RISKY_ASSET=1, DIM_OF_BM=4,
        NP=particles, T=horizon, NUM_OF_dt_FOR_YEAR=12, dt=1/12,
        Q_D_0=1., BETA_D=.05, BETA_F=.1, X_D_0=100., X_F_0=100.,
        GAMMA_DD=.7, GAMMA_DF=.3, GAMMA_FF=.5, GAMMA_FD=.5,
        MU_DELTA_D=params['mu_delta_d'], MU_DELTA_F=params['mu_delta_f'],
        SIGMA_DELTA_D=.2 * np.array([.6, -.6, np.sqrt(.28), 0]).reshape(4, 1),
        SIGMA_DELTA_F=.2 * np.array([.6, .6, 0, np.sqrt(.28)]).reshape(4, 1),
        tp1_df=frames[0], sp1_df=frames[1], jprate_df=frames[2],
        usrate_df=frames[3], fx_df=frames[4],
        # Put the stopping boundary between n-1 and n, so every observation is used.
        T_hat=horizon - (n - .5) / 12,
    )
    for i in range(1, 5):
        config[f'Y{i}_0'] = 0
        config[f'MU_Y{i}'] = params[f'mu_y{i}']
        config[f'SIGMA_Y{i}'] = params[f'sigma_y{i}_coef'] * np.eye(4)[:, i-1:i]
        config[f'STATE_NOISE_{i}'] = 1
    for i, noise in enumerate([.01, .01, .02, .02, .01], 1):
        config[f'OBS_NOISE_{i}'] = noise
    for prefix in ['d', 'f', 'ad', 'bd', 'af', 'bf']:
        for i in range(1, 5):
            config[f'{prefix}_{i}'] = params[f'{prefix}_{i}']
    return ParticleFilter(**config)


def evaluate(params, frames, particles=1000):
    pf = make_filter(params, frames, particles)
    result = pf.filtering()
    n = len(frames[0])
    llh = result[7]
    if len(result[8]) != n or not np.isfinite(llh).all():
        raise FloatingPointError('Invalid likelihood or incomplete filter horizon')
    # The objective averages particle observation log-densities over the
    # padded horizon. It differs from a marginal log-likelihood.
    return float(np.mean(np.mean(llh, axis=1))), result


def scaled_fit(frames, result):
    """Pair scaled observations with the filtered particle means used for the search."""
    n = len(frames[0])
    stocks, rates, fx, s_d0, s_f0, r_d0, r_f0 = result[:7]
    fitted = [
        stocks[:n, :, 0].mean(axis=1) / s_d0,
        stocks[:n, :, 1].mean(axis=1) / s_f0,
        rates[:n, :, 0].mean(axis=1) / r_d0,
        rates[:n, :, 1].mean(axis=1) / r_f0,
        fx[:n, :, 0].mean(axis=1),
    ]
    fit = pd.DataFrame({'date': frames[0].date})
    for name, frame, values in zip(MODEL_COLUMNS, frames, fitted, strict=True):
        fit[name + '_observed'] = frame.scaled_value
        fit[name + '_fitted'] = values
    return fit
