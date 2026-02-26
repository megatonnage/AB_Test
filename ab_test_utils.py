from statsmodels.stats.proportion import proportions_ztest

def perform_ab_test(conversions_A, conversions_B, n_A, n_B):
    """
    Performs a Z-test for two proportions.

    Args:
        conversions_A (int): Number of conversions for group A.
        conversions_B (int): Number of conversions for group B.
        n_A (int): Sample size for group A.
        n_B (int): Sample size for group B.

    Returns:
        tuple: (z_stat, p_value)
    """
    conversions = [conversions_B, conversions_A]
    nobs = [n_B, n_A]

    z_stat, p_value = proportions_ztest(conversions, nobs, alternative='larger')
    return z_stat, p_value
