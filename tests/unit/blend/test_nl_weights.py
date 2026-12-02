from unittest.mock import AsyncMock, patch

import numpy as np
import pandas as pd
import pytest

from site_forecast_app.blend.config import BlendConfig
from site_forecast_app.blend.weights import (
    calculate_optimal_blend_weights,
    get_blend_weights,
    infer_backup_model_name,
    make_avg_mae_func,
)

# ---------------------------------------------------------------------------
# Tests for get_blend_weights
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_blend_weights_missing_init_times(blend_config: BlendConfig):
    """Verify weights fallback to penalty logic when models missing."""
    t0 = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    location_uuid = "test-uuid"
    max_horizon = pd.Timedelta("48h")

    # Create MAE scorecard where nl_regional_da_ecmwf is better than nl_regional_pv_ecmwf_mo_sat
    horizons = [pd.Timedelta("30min"), pd.Timedelta("1h")]
    df_mae = pd.DataFrame(
        {
            "nl_regional_da_ecmwf": [1.0, 1.5],
            "nl_regional_pv_ecmwf_mo_sat": [2.0, 2.5],
            "backup_blend": [5.0, 5.0],
        },
        index=horizons,
    )

    # Mock extract_latest_nl_init_times to return an incomplete dict
    mock_client = AsyncMock()

    with patch(
        "site_forecast_app.blend.weights.fetch_latest_nl_init_times", new_callable=AsyncMock,
    ) as mock_fetch:
        # only nl_regional_da_ecmwf has a recent init_time
        mock_fetch.return_value = {
            "nl_regional_da_ecmwf": pd.Timestamp("2024-06-01 11:30", tz="UTC"),
        }

        weights_df = await get_blend_weights(
            t0=t0,
            location_uuid=location_uuid,
            df_mae=df_mae,
            max_horizon=max_horizon,
            client=mock_client,
            config=blend_config,
        )

    assert weights_df is not None
    assert "nl_regional_da_ecmwf" in weights_df.columns
    # nl_regional_pv_ecmwf_mo_sat has penalty and is worse, so maybe only backup shows up.
    # Check that at least the fallback is there.
    assert len(weights_df) > 0 # At least 1 valid horizon after shifting

    # The weight sum at the row should be close to 1.0
    weight_sum = weights_df.sum(axis=1)
    assert (weight_sum > 0.99).all() and (weight_sum < 1.01).all()

@pytest.mark.asyncio
async def test_get_blend_weights_all_fail(blend_config: BlendConfig):
    """Verify no weights are produced when no initialisation times exist."""
    t0 = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    df_mae = pd.DataFrame({"nl_regional_da_ecmwf": [1.0]}, index=[pd.Timedelta("30min")])

    with patch(
        "site_forecast_app.blend.weights.fetch_latest_nl_init_times", new_callable=AsyncMock,
    ) as mock_fetch:
        mock_fetch.return_value = {}

        weights_df = await get_blend_weights(
            t0=t0,
            location_uuid="u",
            df_mae=df_mae,
            max_horizon=pd.Timedelta("30min"),
            client=AsyncMock(),
            config=blend_config,
        )
        assert weights_df.empty

@pytest.mark.asyncio
async def test_get_blend_weights_intraday_then_day_ahead(blend_config: BlendConfig):
    """Verify intraday blending is applied on top of the day-ahead blend."""
    config = blend_config.model_copy(
        update={
            "day_ahead_candidate_models": ["nl_regional_da_ecmwf", "nl_regional_da_ecmwf_mo"],
            "intraday_candidate_models": ["nl_regional_intra_ecmwf_mo_sat_pv"],
        },
    )

    t0 = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    max_horizon = pd.Timedelta("36h")

    horizons = pd.timedelta_range(
        start="15min",
        end="36h",
        freq="15min",
    )

    df_mae = pd.DataFrame(
        {
            "nl_regional_da_ecmwf": 5.0,
            "nl_regional_da_ecmwf_mo": [
                5.0 if horizon <= pd.Timedelta(hours=8) else 2.0
                for horizon in horizons
            ],
            "nl_regional_intra_ecmwf_mo_sat_pv": [
                1.0 if horizon <= pd.Timedelta(hours=8) else np.nan
                for horizon in horizons
            ],
        },
        index=horizons,
    )

    with patch(
        "site_forecast_app.blend.weights.fetch_latest_nl_init_times",
        new_callable=AsyncMock,
    ) as mock_fetch:
        mock_fetch.return_value = {
            "nl_regional_da_ecmwf_mo": t0,
            "nl_regional_da_mo": t0,
            "nl_regional_intra_ecmwf_mo_sat_pv": t0,
        }
        weights_df = await get_blend_weights(
            t0=t0,
            location_uuid="test-uuid",
            df_mae=df_mae,
            max_horizon=max_horizon,
            client=AsyncMock(),
            config=config,
        )
        # Intraday model dominates before the taper.
        assert (
            weights_df.loc[
                "2024-06-01 19:00:00+00:00",
                "nl_regional_intra_ecmwf_mo_sat_pv",
                ] == pytest.approx(1.0)
        )

        assert (
            weights_df.loc[
                "2024-06-01 19:45:00+00:00",
                "nl_regional_da_ecmwf_mo",
            ]
            == pytest.approx(0.5)
        )

        assert (
            weights_df.loc[
                "2024-06-01 20:15:00+00:00",
                "nl_regional_da_ecmwf_mo",
            ]
            == pytest.approx(1.0)
        )
        assert pd.isna(
            weights_df.loc[
                "2024-06-01 20:15:00+00:00",
                "nl_regional_intra_ecmwf_mo_sat_pv",
            ],
        )
def test_candidate_unavailable_falls_back_to_backup():
    horizons = pd.timedelta_range(
        start="15min",
        periods=40,
        freq="15min",
    )
    df_mae = pd.DataFrame(
        {
            "candidate": [
                1.0 if horizon <= pd.Timedelta(hours=8) else np.nan
                for horizon in horizons
            ],
            "backup": [5.0] * len(horizons),
        },
        index=horizons,
    )

    weights = calculate_optimal_blend_weights(
        df_mae=df_mae,
        backup_model_name="backup",
        candidate_models=["candidate"],
        kernel=[0.75, 0.5, 0.25],
        score_func=make_avg_mae_func(
            pd.Timedelta(hours=8),
            pd.Timedelta(minutes=15),
        ),
        min_forecast_horizon=pd.Timedelta(minutes=15),
    )

    after_eight_hours = weights.index > pd.Timedelta(hours=8)

    assert weights.loc[after_eight_hours, "candidate"].isna().all()
    assert (weights.loc[after_eight_hours, "backup"] == 1.0).all()


def test_infer_backup_model_name_prefers_longest_horizon_then_lowest_mae():
    horizons = pd.timedelta_range(start="15min", periods=4, freq="15min")
    df_mae = pd.DataFrame(
        {
            "short": [0.1, 0.1, np.nan, np.nan],
            "long_worse": [2.0, 2.0, 2.0, 2.0],
            "long_better": [1.0, 1.0, 1.0, 1.0],
        },
        index=horizons,
    )
    assert infer_backup_model_name(df_mae) == "long_better"


@pytest.mark.asyncio
async def test_get_blend_weights_ignores_models_without_a_run(blend_config: BlendConfig):
    """Verify a lower-MAE model with no recent run is not used."""
    t0 = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    horizons = pd.timedelta_range(start="15min", end="36h", freq="15min")
    df_mae = pd.DataFrame(
        {"nl_regional_da_ecmwf_mo": 1.0, "nl_regional_da_mo": 2.0},
        index=horizons,
    )

    with patch(
        "site_forecast_app.blend.weights.fetch_latest_nl_init_times", new_callable=AsyncMock,
    ) as mock_fetch:
        mock_fetch.return_value = {"nl_regional_da_ecmwf_mo": t0}

        weights_df = await get_blend_weights(
            t0=t0,
            location_uuid="u",
            df_mae=df_mae,
            max_horizon=pd.Timedelta("36h"),
            client=AsyncMock(),
            config=blend_config.model_copy(
                update={"day_ahead_candidate_models": list(df_mae.columns)},
            ),
        )

    assert list(weights_df.columns) == ["nl_regional_da_ecmwf_mo"]
    assert (weights_df["nl_regional_da_ecmwf_mo"] == 1.0).all()


@pytest.mark.asyncio
async def test_get_blend_weights_with_model_suffix(blend_config: BlendConfig):
    """Init times are fetched for {model}_pia and mapped back to the scorecard names."""
    t0 = pd.Timestamp("2024-06-01 12:00", tz="UTC")
    horizons = pd.timedelta_range(start="15min", end="36h", freq="15min")
    df_mae = pd.DataFrame(
        {"nl_regional_da_ecmwf_mo": 1.0, "nl_regional_da_mo": 2.0},
        index=horizons,
    )
    config = blend_config.model_copy(
        update={"model_suffix": "_pia", "day_ahead_candidate_models": list(df_mae.columns)},
    )

    with patch(
        "site_forecast_app.blend.weights.fetch_latest_nl_init_times", new_callable=AsyncMock,
    ) as mock_fetch:
        mock_fetch.return_value = {"nl_regional_da_ecmwf_mo_pia": t0}

        weights_df = await get_blend_weights(
            t0=t0,
            location_uuid="u",
            df_mae=df_mae,
            max_horizon=pd.Timedelta("36h"),
            client=AsyncMock(),
            config=config,
        )

    assert all(m.endswith("_pia") for m in mock_fetch.call_args.kwargs["model_names"])
    assert list(weights_df.columns) == ["nl_regional_da_ecmwf_mo"]
