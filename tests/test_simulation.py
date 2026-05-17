import numpy as np
import pandas as pd
import pytest

from dr_did.simulation import generate_data

def test_generate_data_shape():
    """Test that the generated data has the correct dimensions."""
    n_sample = 100
    n_periods = 5
    
    df = generate_data(n_sample=n_sample, n_groups=3, n_periods=n_periods, te_scale=2.0)
    
    # Check total rows (panel should be N x T)
    assert len(df) == n_sample * n_periods
    
    # Check required columns exist
    expected_columns = ['unit_id', 'time', 'group_assignment', 'X1', 'X2', 'D', 'unit_fe', 'Y_0', 'Y']
    for col in expected_columns:
        assert col in df.columns

def test_generate_data_treatment_assignment():
    """Test that treatment indicator D is assigned correctly based on time and group."""
    df = generate_data(n_sample=100, n_groups=4, n_periods=10)
    
    # Never treated group should always have D = 0
    never_treated = df[df['group_assignment'] == 0]
    assert (never_treated['D'] == 0).all()
    
    # Treated groups should have D=1 only when time >= group_assignment
    treated = df[df['group_assignment'] > 0]
    active_periods = treated[treated['time'] >= treated['group_assignment']]
    inactive_periods = treated[treated['time'] < treated['group_assignment']]
    
    assert (active_periods['D'] == 1).all()
    assert (inactive_periods['D'] == 0).all()

def test_treatment_effect_applied():
    """Test that Y = Y_0 + te_scale exactly when D = 1."""
    te_scale = 2.5
    df = generate_data(n_sample=50, te_scale=te_scale)
    
    # When treated, difference should be exactly the treatment effect
    treated_obs = df[df['D'] == 1]
    np.testing.assert_allclose(treated_obs['Y'] - treated_obs['Y_0'], te_scale)
    
    # When not treated, Y should exactly equal Y_0
    control_obs = df[df['D'] == 0]
    np.testing.assert_allclose(control_obs['Y'], control_obs['Y_0'])
