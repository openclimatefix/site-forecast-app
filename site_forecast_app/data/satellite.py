"""Download and unzip satellite data."""
import logging
import os
import tempfile
from datetime import UTC, timedelta

import fsspec
import icechunk
import numpy as np
import pandas as pd
import xarray as xr
import yaml
import zarr
from ocf_data_sampler.config.load import load_yaml_configuration

log = logging.getLogger(__name__)


def open_satellite_data(s3_icechunk_path: str, region: str) -> xr.Dataset | None:
    """Open the satellite data from the given s3 icechunk path.

    Args:
        s3_icechunk_path: The s3 path to the icechunk containing the satellite
        region: The s3 region where the icechunk is stored
    """
    log.info(f"Opening satellite data from {s3_icechunk_path} in region {region}")
    if "s3://" in s3_icechunk_path:
        bucket, _, path = s3_icechunk_path.removeprefix("s3://").partition("/")

        store = icechunk.s3_storage(
            bucket=bucket,
            prefix=path,
            from_env=True,
            region=region,
        )
    else:
        store = icechunk.local_filesystem_storage(path=s3_icechunk_path)

    try:
        repo = icechunk.Repository.open(store)
        session = repo.readonly_session("main")
        ds = xr.open_zarr(session.store, consolidated=False)

        if "channel" in ds.dims:
            ds = ds.rename({"channel": "variable"})

        # Slice and load into memory for processing
        t0 = ds.time.max().values
        ds = (
            ds
            .sortby("time")
            .drop_duplicates("time", keep="last")
            .sel(time=slice(t0 - pd.Timedelta(hours=3), None))
        )

        log.info(f"Satellite data timestamps: {ds.time.values}, now loading")

    except icechunk.IcechunkError as e:
        log.error(f"Error opening icechunk repository: {e}")
        return None

    # there are lots of data variables, but lets just keep 'data'
    ds = ds[["data"]]

    return ds



def check_and_order_time_increasing(ds: xr.Dataset) -> xr.Dataset:
    """Check that the time dimension is increasing."""
    time = pd.DatetimeIndex(ds.time)
    if not (time.is_monotonic_increasing):
        log.warning("Time dimension is not increasing, sorting by time")
        ds = ds.sortby("time")
    return ds

def satellite_scale_minmax(ds: xr.Dataset) -> xr.Dataset:
    """Scale the satellite dataset via min-max to [0,1] range."""
    log.info("Scaling satellite data to 0,1] range via min-max")

    channels = ds.variable.values
    # min and max values for each variable (same length as `variable`
    # and in the same order)
    min_vals = np.array(
            [
                -2.5118103,
                -64.83977,
                63.404694,
                2.844452,
                199.10002,
                -17.254883,
                -26.29155,
                -1.1009827,
                -2.4184198,
                199.57048,
                198.95093,
            ],
            dtype=np.float32,
    )
    max_vals = np.array(
            [
                69.60857,
                339.15588,
                340.26526,
                317.86752,
                313.2767,
                315.99194,
                274.82297,
                93.786545,
                101.34922,
                249.91806,
                286.96323,
            ],
            dtype=np.float32,
    )

    # Create DataArrays for min and max with the 'variable' dimension
    min_da = xr.DataArray(min_vals, coords={"variable": channels}, dims=["variable"])
    max_da = xr.DataArray(max_vals, coords={"variable": channels}, dims=["variable"])

    # Apply scaling
    scaled_ds = (ds.astype(np.float32) - min_da) / (max_da - min_da)
    scaled_ds = scaled_ds.clip(min=0, max=1)  # Ensure values are within [0, 1]
    return scaled_ds.astype(np.float32)


def download_satellite_data(local_satellite_path: str,
                            satellite_source_file_path: str | None = None,
                            scaling_method: str = "constant",
                            satellite_backup_source_file_path: None | str = None,
                            satellite_ice_chunk: None | str = None,
                            satellite_ice_chunk_back_up: None | str = None) -> None:
    """Download the sat data."""
    if os.path.exists(local_satellite_path):
        log.info(f"File already exists at {local_satellite_path}")
        return

    # make sure we have only set one and only one
    if (satellite_ice_chunk is not None and satellite_source_file_path is not None):
        raise Exception("Only one of satellite_ice_chunk or "
                        "satellite_source_file_path should be set.")


    with tempfile.TemporaryDirectory() as tmpdir:

        temporary_satellite_data = f"{tmpdir}/temporary_satellite_data.zarr"
        # we need this to download from s3 and save locally.
        temp_zarr_zip = f"{temporary_satellite_data}.zip"

        if satellite_ice_chunk:
            ds = open_satellite_data(satellite_ice_chunk, region="eu-west-1")
        else:
            ds = download_and_open_zip(file_zip=satellite_source_file_path,
                                temp_zarr_zip=temp_zarr_zip)

        use_backup = False
        if ds is None:
            # we could not load the 5 min satellite file, therefore lets use the backup
            use_backup = True
        else:
            # log the timestamps for satellite data
            times = ds.time.values
            log.info(f"Satellite data timestamps: {times}")

            # possibily download backup satellite
            # if there are not enough time in the current satellite data
            latest_satellite_time = times.max()
            now = pd.Timestamp.now(tz=UTC).replace(tzinfo=None)
            satellite_delay = now - latest_satellite_time

            log.info(f"Latest satellite time: {latest_satellite_time}")
            if satellite_delay > timedelta(minutes=30):
                use_backup = True

        if (use_backup and \
            (satellite_backup_source_file_path is None and not satellite_ice_chunk)) \
                or (satellite_ice_chunk_back_up is None and satellite_ice_chunk):
            log.warning("No backup satellite source file path provided.")
            use_backup = False

        if use_backup:
            log.info("Not enough satellite data available" \
                f"downloading backup from {satellite_backup_source_file_path}")

            temporary_satellite_data = f"{tmpdir}/temporary_satellite_backup_data.zarr"
            if satellite_ice_chunk:
                ds = open_satellite_data(satellite_ice_chunk_back_up, region="eu-west-1")
            else:
                ds = download_and_open_zip(file_zip=satellite_backup_source_file_path,
                                       temp_zarr_zip="sat_backup.zarr.zip")

            times = ds.time.values
            log.info(f"Satellite data timestamps: {times}, before resampling to 5 min")

            ds = ds.chunk(
                chunks={
                    "time": -1,
                    "y_geostationary": len(ds.y_geostationary) // 4,
                    "x_geostationary": len(ds.x_geostationary) // 4,
                    "variable": 1,
                },
            )

            # resample satellite data to 5 minutely data
            dense_times = pd.date_range(ds.time.values.min(), ds.time.values.max(), freq="5min")
            ds = ds.interp(time=dense_times, method="linear", assume_sorted=True)
            times = ds.time.values
            log.info(f"Satellite data timestamps: {times}")

        if scaling_method == "constant":
            log.info("Scaling satellite data to [0,1] range via constant scaling")
            # scale the dataset to 0-1

            scale_factor = int(os.environ.get("SATELLITE_SCALE_FACTOR", 1023))
            log.info(f"Scaling satellite data by {scale_factor} to be between 0 and 1")

            if scale_factor != 1:
                ds = ds / np.float32(scale_factor)
            ds = ds.astype(np.float32)
        elif scaling_method == "minmax":
            log.info("Scaling satellite data to [0,1] range via min-max scaling")
            # scale the dataset to min-max
            ds = satellite_scale_minmax(ds)
        else:
            raise ValueError(f"Unknown scaling method: {scaling_method}")

        # This is important to avoid saving errors
        for v in list(ds.coords.keys()):
            ds[v].encoding.clear()

        for v in list(ds.variables.keys()):
            ds[v].encoding.clear()

        # make the dtype of variables is strings
        ds["variable"] = ds.variable.astype(str)

        # make sure d.data.attrs['area'] is a string
        if "area" in ds.data.attrs and isinstance(ds.data.attrs["area"], dict):
            log.warning("Converting area attrs from dict to string")
            ds.data.attrs["area"] = yaml.dump(ds.data.attrs["area"])

        # order timestamps in ascending order
        ds = check_and_order_time_increasing(ds)

        # save the dataset
        ds = ds.chunk(chunks={"time": len(ds.time),
                              "y_geostationary": len(ds.y_geostationary)//4,
                              "x_geostationary": len(ds.x_geostationary)//4,
                              "variable": 1})
        ds.to_zarr(local_satellite_path, mode="a")


def get_valid_satellite_times(satellite_zarr_path: str) -> pd.DatetimeIndex | None:
    """Return the non-NaN satellite timestamps from a saved zarr.

    The downloaded zarr may include a NaN-padded timestamp added for late data;
    those are excluded so validation can detect when real satellite data does not
    reach far enough toward t0. Returns None if the zarr does not exist.
    """
    if not os.path.exists(satellite_zarr_path):
        return None
    ds = xr.open_zarr(satellite_zarr_path)
    nan_dims = [d for d in ds.data.dims if d != "time"]
    valid_mask = ~ds.data.isnull().all(dim=nan_dims)
    return pd.to_datetime(ds.time.values[valid_mask.values])


def check_model_satellite_inputs_available(
    data_config_filename: str,
    t0: pd.Timestamp,
    sat_datetimes: pd.DatetimeIndex | None,
    country: str,
) -> bool:
    """Checks whether the model can be run given the current satellite delay.

    Args:
        data_config_filename: Path to the data configuration file
        t0: The init-time of the forecast
        sat_datetimes: The available satellite timestamps
        country: The country for which the model is being run

    Returns:
        bool: Whether the satellite data satisfies that specified in the config
    """
    input_config = load_yaml_configuration(data_config_filename).input_data

    available = True

    # Only check if using satellite data
    model_uses_satellite = hasattr(input_config, "satellite") and (
        input_config.satellite is not None
    )

    # In case the model does not require satellite
    if not model_uses_satellite:
        available = True

    # In case the model requires satellite but none is available
    elif model_uses_satellite and (sat_datetimes is None):
        available = False

    # In case the model requires satellite and some is available
    elif model_uses_satellite:
        # Take into account how recently the model tries to slice satellite data from
        # interval_[start/end]_minutes is relative to t0 so negative means before t0
        interval_start_minutes = input_config.satellite.interval_start_minutes
        interval_end_minutes = input_config.satellite.interval_end_minutes

        # Take into account the dropout the model was trained with
        # If the model was trained with dropout, we can allow the satellite data to be
        # delayed by most negative dropout time
        if input_config.satellite.dropout_fraction > 0:
            interval_end_minutes = min(
                interval_end_minutes,
                np.array(input_config.satellite.dropout_timedeltas_minutes).min(),
            )
        # assume all European satellite data used in this app is 5min here
        frequency = "15min" if country == "india" else "5min"

        expected_datetimes = pd.date_range(
            t0 + pd.Timedelta(f"{int(interval_start_minutes)}min"),
            t0 + pd.Timedelta(f"{int(interval_end_minutes)}min"),
            freq=frequency,
        )

        # Check if any of the expected datetimes are missing
        missing_time_steps = np.setdiff1d(expected_datetimes, sat_datetimes, assume_unique=True)

        available = len(missing_time_steps) == 0

        if len(missing_time_steps) > 0:
            log.info(f"Some satellite timesteps for {t0=} missing: \n{missing_time_steps}")

    return available


def download_and_open_zip(file_zip:str, temp_zarr_zip:str="sat_min.zarr.zip") -> None | xr.Dataset:
    """Download and unzip the satellite data.

    Args:
        file_zip: The path to the zip file containing the satellite data.
        temp_zarr_zip: The path to the temporary zarr zip file.
    """
    # download satellite data
    fs = fsspec.open(file_zip).fs
    if fs.exists(file_zip):
        log.info(
            f"Downloading satellite data from {file_zip} "
            f"to {temp_zarr_zip}",
        )
        fs.get(file_zip, temp_zarr_zip)
        log.info(f"Openening zipped zarr {temp_zarr_zip}")

        store = zarr.storage.ZipStore(path=temp_zarr_zip, mode="r")
        return xr.open_zarr(store)
    else:
        log.error(f"Could not find satellite data at {file_zip}")
