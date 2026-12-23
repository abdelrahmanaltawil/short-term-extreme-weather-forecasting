"""The station record: read from the research data store, then cleaned.

Every weather variable is joined on the local standard hour. Both steps run before the run
folder exists, so an unreadable store or an invalid record creates no run. The station inventory
gives the station's timezone. ECCC's climate-hourly observations give every weather variable but
precipitation, which comes from ECCC's HLY01 archive and is checked against climate-hourly's
own. Both hold the same hourly totals wherever both have one, but the climate-hourly service no
longer returns 310 of the hours the published study observed (ECCC has since revised 289 hours
of July 2022 to missing and does not serve 21 others), while HLY01 still equals the published
record in every hour. Store variables are translated to `WeatherVariable` names here and nowhere
else.
"""

from dataclasses import dataclass
from datetime import timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import research_store

from helpers.definitions.config import DataConfig
from helpers.definitions.value_domain import (
    HOUR,
    TIME_INDEX,
    CleanRecord,
    RawRecord,
    RecordSources,
    StoreSnapshot,
    WeatherVariable,
    is_wet,
)


@dataclass(frozen=True)
class StoreVariable:
    """A weather variable as the store's observation datasets name it, and its stored unit."""

    name: str
    unit: str


# The store datasets the record is read from. The loader is written for exactly these: the
# variable names and units below, each dataset's clock and HLY01's resolution. Another dataset
# would need its own, so the names are constants rather than settings.
OBSERVATIONS_DATASET = "eccc_climate_hourly_observations"  # every other weather variable
PRECIPITATION_DATASET = "eccc_hly01_observations"  # hourly precipitation, as published
STATIONS_DATASET = "eccc_station_inventory"  # each station's timezone
# Loading converts nothing, so a variable stored in another unit is refused. Wind direction
# is in degrees, where the published study's files had tens of degrees; the Spearman
# correlations rank the values, so the scale leaves them unchanged.
STORE_VARIABLES = {
    WeatherVariable.TEMPERATURE: StoreVariable("air_temperature", "degC"),
    WeatherVariable.DEW_POINT_TEMPERATURE: StoreVariable("dew_point_temperature", "degC"),
    WeatherVariable.RELATIVE_HUMIDITY: StoreVariable("relative_humidity", "%"),
    WeatherVariable.PRECIPITATION: StoreVariable("precipitation_amount_1h", "mm"),
    WeatherVariable.WIND_DIRECTION: StoreVariable("wind_direction", "degree_true"),
    WeatherVariable.WIND_SPEED: StoreVariable("wind_speed", "km/h"),
    WeatherVariable.VISIBILITY: StoreVariable("visibility", "km"),
    WeatherVariable.STATION_PRESSURE: StoreVariable("station_pressure", "kPa"),
    WeatherVariable.HUMIDEX: StoreVariable("humidex", "1"),
    WeatherVariable.WIND_CHILL: StoreVariable("wind_chill", "1"),
}
# An hour's ECCC label is the end of the hour, in local standard time. How far each dataset's
# stored interval runs behind that label: climate-hourly stores exactly the hour ending at the
# label; HLY01 files each total one hour late (a defect the store documents), so its interval
# starts where ECCC's hour ends. Once the store corrects HLY01, its delay is zero; until this
# constant follows, the agreement check in `load_record` refuses the record instead of
# shifting every total by an hour.
OBSERVATIONS_DELAY = pd.Timedelta(0)
PRECIPITATION_DELAY = HOUR
# ECCC publishes hourly precipitation to 0.1 mm. HLY01 records tenths of a millimetre and the
# store multiplies by 0.1, so some amounts come back one binary digit away from the published
# decimal (3 * 0.1 is 0.30000000000000004). Rounding to the published resolution restores
# them and leaves climate-hourly's values, stored as published, unchanged.
PRECIPITATION_DECIMALS = 1
# Station-inventory variable naming the station's IANA timezone.
TIMEZONE_VARIABLE = "timezone_name"
# Beyond a one-hour daylight-saving shift the standard offset is ambiguous (zoneinfo reports
# two hours for America/Inuvik in 2004, whose standard and daylight offsets differ by one).
# The store resolves such days from the nearest month without daylight saving, a search not
# repeated here, so they are refused rather than risk a clock that differs from the store's.
MAX_DAYLIGHT_SHIFT = timedelta(hours=1)
# The first quartile and third quartile of the wet hours define the outlier bound.
LOWER_QUARTILE = 0.25
UPPER_QUARTILE = 0.75


def load_record(data: DataConfig) -> RawRecord:
    """Every hour of the period with every weather variable, from the research data store.

    This is the only function that reads the store. The station inventory gives the
    station's timezone, whose standard offset turns the store's UTC intervals back into
    ECCC's local standard time (daylight saving never applies). Precipitation comes from
    HLY01 and every other variable from climate-hourly.

    The two datasets' precipitation is compared in every hour both observed, and any
    difference stops the load: this catches a clock that no longer matches its delay
    constant and a value revised in one dataset but not the other. It compares nothing
    else, so these pass unnoticed: a value revised to missing in either dataset, an hour
    only one dataset holds (a total only HLY01 holds is used unchecked; an hour only
    climate-hourly holds has no precipitation), and the same revision made in both.

    Args:
        data: The store, station and period of the configuration.

    Returns:
        One row per hour of the period, NaN where a variable was not observed, and the
        store snapshots that were read.

    Raises:
        FileNotFoundError: No store at the configured path.
        KeyError: The installed research store does not declare a dataset or one of its
            variables.
        ValueError: The store holds nothing of a dataset for the station and period (not
            ingested, or a period outside the stored record); the inventory does not have
            exactly one row with a timezone for the station; the station's standard offset is
            undetermined or changes during the period; a dataset stores a variable in another
            unit, has no observed value in the period, repeats an hour or returns one off the
            period's hours; or the two datasets' precipitation differs in an hour both
            observed.
    """
    start, end = pd.Timestamp(data.period.start), pd.Timestamp(data.period.end)
    hours = pd.date_range(start, end, freq="h", inclusive="left", name=TIME_INDEX)
    try:
        inventory = research_store.load(
            STATIONS_DATASET,
            entity=data.climate_id,
            variable=[TIMEZONE_VARIABLE],
            store=data.store_path,
        )
    # KeyError is a LookupError, so it is caught first: an undeclared dataset is a store
    # installed from the wrong revision, not a dataset waiting to be ingested.
    except KeyError:
        raise
    except LookupError as error:
        raise ValueError(
            f"The store at {data.store_path} holds no {STATIONS_DATASET} ({error}); ingest it "
            "(paper/REPRODUCE.md)."
        ) from error
    if len(inventory) != 1:
        raise ValueError(
            f"{STATIONS_DATASET} has {len(inventory)} rows for climate station "
            f"{data.climate_id}; expected exactly one."
        )
    timezone_name = inventory[TIMEZONE_VARIABLE].iloc[0]
    if not isinstance(timezone_name, str) or not timezone_name:
        raise ValueError(
            f"{STATIONS_DATASET} has no timezone for climate station {data.climate_id}."
        )
    offset = _standard_utc_offset(timezone_name, start, end)

    weather, weather_snapshot = _read_hours(
        data, OBSERVATIONS_DATASET, list(WeatherVariable), hours, offset, OBSERVATIONS_DELAY
    )
    totals, totals_snapshot = _read_hours(
        data,
        PRECIPITATION_DATASET,
        [WeatherVariable.PRECIPITATION],
        hours,
        offset,
        PRECIPITATION_DELAY,
    )
    precipitation = totals[WeatherVariable.PRECIPITATION].round(PRECIPITATION_DECIMALS)
    reported = weather[WeatherVariable.PRECIPITATION]
    both = precipitation.notna() & reported.notna()
    differ = both & (precipitation != reported)
    if differ.any():
        raise ValueError(
            f"{PRECIPITATION_DATASET} and {OBSERVATIONS_DATASET} report different "
            f"precipitation in {differ.sum()} of the {both.sum()} hours both observed, first "
            f"{differ[differ].index[0]}. A dataset's clock no longer matches its delay "
            "constant, or a value was revised in one dataset only; the record will not guess "
            "which."
        )
    sources = RecordSources(
        observations=weather_snapshot,
        precipitation=totals_snapshot,
        climate_stations=StoreSnapshot(STATIONS_DATASET, inventory.attrs["snapshot_id"]),
        timezone_name=timezone_name,
        utc_offset_hours=offset / HOUR,
    )
    hourly = weather.assign(**{WeatherVariable.PRECIPITATION.value: precipitation})
    return RawRecord(hourly, sources)


def _read_hours(
    data: DataConfig,
    dataset_name: str,
    variables: list[WeatherVariable],
    hours: pd.DatetimeIndex,
    offset: pd.Timedelta,
    delay: pd.Timedelta,
) -> tuple[pd.DataFrame, StoreSnapshot]:
    """The variables of one store dataset in each of the hours, and the snapshot read.

    An hour's label is its interval end in local standard time (UTC + `offset`) minus the
    dataset's `delay`. Only one-hour intervals are read: HLY01 also holds 5- and 15-minute
    ones. Returns NaN where the dataset has no value for an hour.
    """
    spec = research_store.describe(dataset_name)
    for variable in variables:
        stored = STORE_VARIABLES[variable]
        unit = spec.variable(stored.name).unit
        if unit != stored.unit:
            raise ValueError(
                f"{dataset_name}.{stored.name} is in {unit!r}; the study reads {variable} in "
                f"{stored.unit!r}."
            )
    # The store selects intervals by their start: the hour labelled H starts at H - 1 h + delay.
    start, end = hours[0], hours[-1] + HOUR
    try:
        frame = research_store.load(
            dataset_name,
            entity=data.climate_id,
            variable=[STORE_VARIABLES[variable].name for variable in variables],
            start=(start - HOUR + delay - offset).tz_localize("UTC"),
            end=(end - HOUR + delay - offset).tz_localize("UTC"),
            store=data.store_path,
        )
    except KeyError:
        raise  # undeclared, as in `load_record`
    except LookupError as error:
        raise ValueError(
            f"The store at {data.store_path} holds no {dataset_name} for climate station "
            f"{data.climate_id} from {start} to {end} (local standard time) ({error}). Ingest "
            "the dataset (paper/REPRODUCE.md) or set data.period to hours it holds."
        ) from error
    hourly = frame[frame[spec.time_end_field] - frame[spec.time_start_field] == HOUR]
    ends = pd.DatetimeIndex(hourly[spec.time_end_field]).tz_convert("UTC").tz_localize(None)
    labels = pd.DatetimeIndex(ends.as_unit("ns") + offset - delay, name=TIME_INDEX)
    if labels.has_duplicates:
        repeated = labels[labels.duplicated()]
        raise ValueError(
            f"{dataset_name} repeats {len(repeated)} hours of climate station "
            f"{data.climate_id}, first {repeated[0]}."
        )
    outside = labels.difference(hours)
    if not outside.empty:
        raise ValueError(
            f"{dataset_name} returned {len(outside)} hours that are not whole hours of the "
            f"period, first {outside[0]}."
        )
    values = pd.DataFrame(
        {
            variable.value: hourly[STORE_VARIABLES[variable].name].to_numpy(
                dtype=float, na_value=np.nan
            )
            for variable in variables
        },
        index=labels,
    ).reindex(hours)
    # Rows can exist without a value: the store returns every hour that holds any of the
    # dataset's variables, and flags a missing observation instead of dropping its row.
    if not values.notna().to_numpy().any():
        raise ValueError(
            f"{dataset_name} has no observed {', '.join(variables)} for climate station "
            f"{data.climate_id} from {start} to {end} (local standard time)."
        )
    return values, StoreSnapshot(dataset_name, frame.attrs["snapshot_id"])


def _standard_utc_offset(
    timezone_name: str, start: pd.Timestamp, end: pd.Timestamp
) -> pd.Timedelta:
    """The station's standard UTC offset, which must be the same on every day the period touches.

    The hour labelled H is the interval ending at H, so the period's hours run from one hour
    before `start` to one hour before `end`; every day they touch is checked. The store
    converted each local day with the offset in force at its midnight, minus any
    daylight-saving shift. A period across a change of standard offset has no single clock.
    """
    try:
        zone = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ValueError(f"Unknown station timezone {timezone_name!r}.") from error
    offsets = set()
    for day in pd.date_range((start - HOUR).normalize(), (end - HOUR).normalize()):
        civil = day.to_pydatetime().replace(tzinfo=zone)
        offset, shift = civil.utcoffset(), civil.dst()
        if offset is None or shift is None or abs(shift) > MAX_DAYLIGHT_SHIFT:
            raise ValueError(
                f"{timezone_name} has no determinable standard offset on {day:%Y-%m-%d}; "
                "refusing to guess local standard time."
            )
        offsets.add(offset - shift)
    if len(offsets) != 1:
        hours = sorted(offset / timedelta(hours=1) for offset in offsets)
        raise ValueError(
            f"The standard UTC offset of {timezone_name} changes during the period "
            f"(UTC {', '.join(f'{hour:+g} h' for hour in hours)}); keep the period on one "
            "side of the change."
        )
    return pd.Timedelta(offsets.pop())


def clean_record(record: RawRecord, outlier_iqr_multiplier: float) -> CleanRecord:
    """Keep the hours with observed precipitation, then remove the extreme wet-hour outliers.

    Hours without precipitation are dropped, not filled, as in the published framework.
    Hours above ``Q3 + multiplier * IQR`` of the wet hours (pandas' default linear
    quantiles) are outliers.

    Args:
        record: Every hour of the period as loaded.
        outlier_iqr_multiplier: How many interquartile ranges above Q3 the bound lies.

    Returns:
        The analysed hours, the removed outliers and the bound.
    """
    observed = record.hourly.dropna(subset=[WeatherVariable.PRECIPITATION])
    precipitation = observed[WeatherVariable.PRECIPITATION]
    wet = precipitation[is_wet(precipitation)]
    if wet.empty:
        raise ValueError("The record has no wet hours; the outlier bound is undefined.")
    lower, upper = wet.quantile(LOWER_QUARTILE), wet.quantile(UPPER_QUARTILE)
    bound = upper + outlier_iqr_multiplier * (upper - lower)
    outlier = precipitation > bound
    return CleanRecord(
        hourly=observed[~outlier],
        removed_outliers=observed[outlier],
        outlier_bound_mm=float(bound),
    )
