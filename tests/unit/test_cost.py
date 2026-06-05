from __future__ import annotations

from src.eval.cost import compute_cost


def test_compute_cost_uses_uncached_cached_and_output_rates() -> None:
    usage = {
        "model_deployment": "gpt-test",
        "input_tokens": 1000,
        "cached_input_tokens": 250,
        "uncached_input_tokens": 750,
        "output_tokens": 500,
    }
    pricing = {
        "currency": "USD",
        "deployments": {
            "gpt-test": {
                "input_per_1k": 2.0,
                "cached_input_per_1k": 0.5,
                "output_per_1k": 8.0,
            }
        },
    }

    cost = compute_cost(usage, pricing)

    assert cost["cost_status"] == "ok"
    assert cost["uncached_input_usd"] == 1.5
    assert cost["cached_input_usd"] == 0.125
    assert cost["output_usd"] == 4.0
    assert cost["total_usd"] == 5.625


def test_compute_cost_returns_missing_price_for_null_rates() -> None:
    usage = {"model_deployment": "gpt-test"}
    pricing = {
        "deployments": {
            "gpt-test": {
                "input_per_1k": None,
                "cached_input_per_1k": None,
                "output_per_1k": None,
            }
        }
    }

    assert compute_cost(usage, pricing)["cost_status"] == "missing_price"


def test_compute_cost_returns_missing_usage() -> None:
    assert compute_cost(None, {"deployments": {}})["cost_status"] == "missing_usage"
