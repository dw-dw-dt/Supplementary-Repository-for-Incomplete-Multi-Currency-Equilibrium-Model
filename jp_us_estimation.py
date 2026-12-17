"""Shared settings and transformations for the Japan–US experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

BURN_IN = 24
FACTORS = ['Y1_t', 'Y2_t', 'Y3_t', 'Y4_t']
BIASES = ['a_d', 'b_d', 'a_f', 'b_f']
SERIES = ['topix', 'sp500', 'jp_real_rate', 'us_real_rate', 'real_fx_jpy_per_usd']
SHADOW_DATA = Path(__file__).resolve().parent / 'data_2' / 'shadow_rates.csv'


def baseline_config(frames):
    """Return the final Japan–US parameters in Section 3.2, Table 5."""
    tp, sp, jp, us, fx = frames
    residual = (1 - .6**2 - .6**2)**.5
    return dict(
        NUM_OF_COUNTRY=2, NUM_OF_RISKY_ASSET=1, DIM_OF_BM=4,
        NP=1000, T=31, T_hat=4.5, NUM_OF_dt_FOR_YEAR=12, dt=1/12,
        Q_D_0=1., X_D_0=100., X_F_0=100., BETA_D=.05, BETA_F=.1,
        GAMMA_DD=.7, GAMMA_DF=1-.7, GAMMA_FF=.5, GAMMA_FD=1-.5,
        Y1_0=0, MU_Y1=1,  SIGMA_Y1=.1 * np.array([[1, 0, 0, 0]]).T,
        Y2_0=0, MU_Y2=.5, SIGMA_Y2=.1 * np.array([[0, 1, 0, 0]]).T,
        Y3_0=0, MU_Y3=.1, SIGMA_Y3=.1 * np.array([[0, 0, 1, 0]]).T,
        Y4_0=0, MU_Y4=.1, SIGMA_Y4=.5 * np.array([[0, 0, 0, 1]]).T,
        MU_DELTA_D=.1, MU_DELTA_F=.1,
        SIGMA_DELTA_D=.2 * np.array([[.6, -.6, residual, 0]]).T,
        SIGMA_DELTA_F=.2 * np.array([[.6, .6, 0, residual]]).T,
        d_1=.5, d_2=1, d_3=.5, d_4=-.5,
        f_1=-1, f_2=-.5, f_3=1, f_4=.5,
        # The minus signs on Y2 in the two a functions are included here.
        ad_1=1, ad_2=-1, ad_3=1, ad_4=0,
        bd_1=1, bd_2=1, bd_3=0, bd_4=1,
        af_1=1, af_2=-1, af_3=1, af_4=0,
        bf_1=1, bf_2=1, bf_3=0, bf_4=1,
        STATE_NOISE_1=1, STATE_NOISE_2=1, STATE_NOISE_3=1, STATE_NOISE_4=1,
        # The observation density squares these inputs in the denominator.
        OBS_NOISE_1=.01, OBS_NOISE_2=.01, OBS_NOISE_3=.02, OBS_NOISE_4=.02,
        OBS_NOISE_5=.01,
        tp1_df=tp, sp1_df=sp, jprate_df=jp, usrate_df=us, fx_df=fx,
    )


def with_shadow_rates(frames):
    """Substitute the Krippner series while keeping the baseline scaling."""
    shadow = pd.read_csv(SHADOW_DATA, parse_dates=['date'], float_precision='round_trip')
    shadow = shadow.set_index('date', verify_integrity=True)
    alternative = list(frames)
    for index, column in [(2, 'Japan SSR'), (3, 'US SSR')]:
        base = frames[index]
        rates = base.copy()
        rates['value'] = shadow[column].reindex(base.date).to_numpy()
        if not np.isfinite(rates['value']).all():
            raise ValueError(f'Incomplete values for {column}')
        rates['_value'] = rates['value'] / 100 - rates['expected_inflation_rate']
        low, high = base['_value'].min(), base['_value'].max()
        rates['scaled_value'] = 2 * (rates['_value'] - low) / (high - low)
        alternative[index] = rates
    return tuple(alternative)


def monthly_inputs(frames):
    """Collect raw monthly observations and the exact inputs for the filter."""
    tp, sp, jp, us, fx = frames
    data = pd.DataFrame({
        'date': tp.date, 'topix': tp.value, 'sp500': sp.value,
        'jp_short_pct': jp.value, 'us_short_pct': us.value,
        'jpy_per_usd': fx.value, 'jp_cpi': tp.cpi, 'us_cpi': sp.cpi,
        'jp_inflation_used': jp.expected_inflation_rate,
        'us_inflation_used': us.expected_inflation_rate,
    })
    for name, frame in zip(SERIES, frames, strict=True):
        data[name + '_scaled'] = frame['scaled_value']
    if not np.isfinite(data.iloc[:, 1:].to_numpy(dtype=float)).all():
        raise ValueError('Missing or non-finite input')
    return data


def filtered_states(model, states, dates):
    """Evaluate the bias functions at monthly filtered factor means."""
    paths = states[['t', *FACTORS, 'DELTA_D_t', 'DELTA_F_t']].copy()
    paths.insert(0, 'date', dates.to_numpy())
    paths[BIASES] = np.column_stack(model.home_bias_coefficients(*paths[FACTORS].to_numpy().T))
    return paths


def real_fit(result, frames, reference):
    """Invert the min–max transformation using the baseline extrema in both runs."""
    stocks, rates, fx, sd0, sf0, rd0, rf0 = result[:7]
    n = len(result[-1])
    if n != len(frames[0]):
        raise ValueError('The filtered path does not cover the observation period')
    predictions = [
        stocks[:n, :, 0].mean(axis=1) / sd0,
        stocks[:n, :, 1].mean(axis=1) / sf0,
        rates[:n, :, 0].mean(axis=1) / rd0,
        rates[:n, :, 1].mean(axis=1) / rf0,
        fx[:n, :, 0].mean(axis=1),
    ]
    fit = pd.DataFrame({'date': frames[0].date})
    for name, frame, base, pred in zip(SERIES, frames, reference, predictions, strict=True):
        low, high = base['_value'].min(), base['_value'].max()
        np.testing.assert_allclose(frame.scaled_value.to_numpy(dtype=float) * ((high - low) / 2) + low,
                                   frame['_value'].to_numpy(dtype=float), atol=1e-12)
        fit[name + '_observed'] = frame['_value'].astype(float)
        fit[name + '_fitted'] = (pred * ((high - low) / 2) + low).astype(float)
    if not np.isfinite(fit.iloc[:, 1:]).all().all():
        raise ValueError('Non-finite fit')
    return fit


def rate_components(result, fit):
    """Decompose model rates and FX drift, with Japan minus US spreads."""
    rd0, rf0 = result[5:7]
    components = result[-1][[
        'R_D_t', 'R_F_t', 'weighted_beta_D_t', 'weighted_beta_F_t',
        'weighted_belief_D_t', 'weighted_belief_F_t', 'FX_RISK_PREMIUM_t',
    ]].copy()
    components.insert(0, 'date', fit.date)
    components['model_spread'] = components.R_D_t - components.R_F_t
    components['model_fx_drift'] = components.model_spread + components.FX_RISK_PREMIUM_t
    components['spread_observed'] = fit.jp_real_rate_observed - fit.us_real_rate_observed

    # Use the stored rate means, including initialization, as in the decomposition.
    def restore(mean_rate, initial_rate, observed):
        low, high = observed.min(), observed.max()
        return (mean_rate / initial_rate) * ((high - low) / 2) + low

    components['spread_fitted'] = (
        restore(components.R_D_t, rd0, fit.jp_real_rate_observed)
        - restore(components.R_F_t, rf0, fit.us_real_rate_observed)
    )
    return components


def plot_fit(shown, first_number):
    """Show the five series in manuscript order, in January 2000 prices or annual decimals."""
    labels = ['TOPIX', 'S&P 500', 'Japan real rate', 'U.S. real rate', 'Real USD/JPY']
    symbols = ['S_D', 'S_F', 'r_D', 'r_F', 'Q']
    units = (['Real stock index (January 2000 prices)'] * 2 + ['Real rate (annual decimal)'] * 2
             + ['Real FX (JPY per USD, January 2000 prices)'])
    for i, name in enumerate(SERIES):
        fig = go.Figure()
        fig.add_scatter(x=shown.date, y=shown[name + '_observed'], mode='lines', name=symbols[i])
        fig.add_scatter(x=shown.date, y=shown[name + '_fitted'], mode='lines',
                        name=symbols[i] + ' particle filter')
        fig.update_layout(title=f'Figure {first_number + i}. {labels[i]}', yaxis_title=units[i])
        fig.show(renderer='plotly_mimetype')
