import pytest

from impact.arbitrage import check_no_arbitrage_condition


def test_linear_impact_with_exponential_kernel_is_consistent():
    result = check_no_arbitrage_condition(alpha=1.0, kernel_type="exponential", kernel_params={})

    assert result["consistent"] is True
    assert result["kernel_type"] == "exponential"
    assert result["distance_from_linear"] == pytest.approx(0.0)


def test_concave_impact_with_exponential_kernel_is_inconsistent():
    result = check_no_arbitrage_condition(alpha=0.5, kernel_type="exponential", kernel_params={})

    assert result["consistent"] is False
    assert result["distance_from_linear"] == pytest.approx(0.5)


def test_power_law_kernel_satisfying_necessary_condition_is_consistent():
    result = check_no_arbitrage_condition(
        alpha=0.5, kernel_type="power_law", kernel_params={"gamma": 0.6}
    )

    assert result["consistent"] is True
    assert result["margin"] == pytest.approx(0.1)
    assert result["necessary_only"] is True


def test_power_law_kernel_violating_necessary_condition_is_inconsistent():
    result = check_no_arbitrage_condition(
        alpha=0.5, kernel_type="power_law", kernel_params={"gamma": 0.3}
    )

    assert result["consistent"] is False
    assert result["margin"] == pytest.approx(-0.2)


def test_unknown_kernel_type_raises_clear_error():
    with pytest.raises(ValueError, match="kernel_type"):
        check_no_arbitrage_condition(alpha=0.5, kernel_type="gaussian", kernel_params={})
