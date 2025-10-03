import pandas as pd
from datetime import date

import app


def test_months_between_basic():
    assert app.months_between(date(2020, 1, 1), date(2021, 1, 1)) == 12
    assert app.months_between(date(2020, 1, 1), date(2020, 2, 1)) == 1


def test_monthly_return_from_cagr():
    annual = 0.12
    m = app.monthly_return_from_cagr(annual)
    # (1+m)^12 should be close to 1+annual
    approx = (1 + m) ** 12 - 1
    assert abs(approx - annual) < 1e-6


def test_simulate_nav_sip_increasing():
    months = [date(2020, m, 1) for m in range(1, 7)]
    nav_df = pd.DataFrame({
        'date': [date(2020, m, 1) for m in range(1, 7)],
        'nav': [100, 101, 102, 103, 104, 105]
    })
    v, c = app.simulate_nav_sip(months, nav_df, monthly_invest=1000)
    assert len(v) == len(months)
    assert len(c) == len(months)
    # Contributions should be linear 1000, 2000, ...
    assert abs(c.iloc[-1] - 6000) < 1e-6
    # Value should be >= contributions for increasing NAV
    assert v.iloc[-1] >= c.iloc[-1]
