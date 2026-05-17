import numpy as np
import pandas as pd
import statsmodels.api as sm

def generate_data(
    n_sample: int=1000, 
    n_groups: int=10, 
    n_periods: int=10, 
    te_scale: float=0.5):
    """
    Generate data with treatment effects across different groups and 
    time periods
    
    """
    
    np.random.seed(1491)

    # ---- 1. Unit-Level Covariates -----------------------------------------
    X1 = np.random.normal(0, 1, size=n_sample)
    X2 = np.random.binomial(1, 0.5, size=n_sample)

    # ---- 2. Treatment group assignment ------------------------------------
    #   0 = never treated
    #   Groups 1 through n_groups-1 are progressively treated
    #   score based on covariates to determine treatmnt probability
    score = 0.5 * X1 + 0.8 * X2

    # assign units into groups based on percentile of score
    # higher scores are assigned to earlier treatment groups
    bins = np.quantile(score, np.linspace(0, 1, n_groups + 1))
    bins[-1] += 0.01

    # digitize returns the index of the bin that each score falls into
    # n_groups - digitize ensures that higher scores get higher group numbers
    # group_assignment = 0 means never treated
    # group_assignment > 0 means treated starting at period = group_assignment
    group_assignment = n_groups - np.digitize(score, bins[1:-1])

    # lowest bin is never treated
    group_assignment[group_assignment == n_groups] = 0

    # ---- 3. Generate Panel (long format) ----------------------------------
    unit_id = np.arange(n_sample)

    # repeat each unit for n_periods as a dataframe
    df = pd.DataFrame({
        'unit_id': np.repeat(unit_id, n_periods),
        'time': np.tile(np.arange(n_periods), n_sample),
        'group_assignment': np.repeat(group_assignment, n_periods),
        'X1': np.repeat(X1, n_periods),
        'X2': np.repeat(X2, n_periods),
    })

    # D is the active period indicator, when a unit transitions into treatment
    # for the first time
    df['D'] = ((df['time'] >= df['group_assignment']) * (df['group_assignment'] > 0)).astype(int)

    # ---- 4. Generate outcomes aka treatment effects -----------------------
    # base outcome (unit fixed effect + time fixed effect + noise) -- this 
    # applies to all units
    # time treand depends on covariates X1 and X2 
    # non-linear trend (X1^2) to allow for model misspecification --> We will
    # see if and how this matters for DR's ability to recover the ATE.

    unit_fe = np.random.normal(0, 1, size=n_sample)
    time_fe = df['time'] * 0.5

    df['unit_fe'] = np.repeat(unit_fe, n_periods)

    # Y_0: potential outcome without treatment
    # time trend multiplied by covariates

    df['Y_0'] = (
        df['unit_fe'] +
        time_fe +
        (0.3 * df['X1'] + 0.2 * (df['X2'] + 0.1 * df['X1']**2)) * df['time'] +
        np.random.normal(0, 0.5, size=len(df))
    )
    
    # Y: Observed treatment outcome = Y_0 + Treatment Effect if actively treated
    # Treatment effect is constant
    df['Y'] = df['Y_0'] + df['D'] * te_scale

    return df
    
