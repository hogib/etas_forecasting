"""Split boundaries and fixed choices, shared by every command.

The splits mirror `gnss_forecasting` (src/gnss_forecasting/protocol.py there):
train 2009-2013, validation 2014-2015, test from 2016. Nothing in this repo
reads catalog events at or after VAL_START unless a command is given
`--allow-heldout`, which none of the documented commands use, or
`--allow-validation`, which opens 2014-2015 only for the forward run of the
training-year fit (labels, val-check; the user's go of 2026-12-01). The validation
period is for the committed single score of the physical-data comparison,
and the test period waits for the user's freeze.
"""
import numpy as np

TRAIN_START = np.datetime64("2009-01-01")
VAL_START = np.datetime64("2014-01-01")
TEST_START = np.datetime64("2016-01-01")

# Days since this epoch are the time unit everywhere.
EPOCH = np.datetime64("2000-01-01T00:00:00")

# Projection centre for the azimuthal equidistant projection (km).
PROJ_CENTER = (39.0, 35.5)  # lat, lon

# Target and auxiliary boxes (lon0, lon1, lat0, lat1). Events in the target box
# are fitted. Events in the auxiliary box outside it only trigger.
TARGET_BOX = (26.0, 45.0, 36.0, 42.0)
AUX_BOX = (25.0, 46.0, 35.0, 43.0)


def check_end(end, allow_heldout=False, allow_validation=False):
    """Refuses a time window that reaches into validation or test.

    Args:
        end: numpy datetime64, the exclusive end of the window.
        allow_heldout: Lifts the guard. No documented command sets it.
        allow_validation: Opens the validation years only (the user's go of 2026-12-01 for
            the forward run of the training-year fit). The test years stay refused.

    Raises:
        ValueError: When `end` is after VAL_START and the guard is on, or after
            TEST_START with only the validation years opened.
    """
    if allow_heldout:
        return
    end = np.datetime64(end)
    if allow_validation:
        if end > TEST_START:
            raise ValueError(f"window ends {end}, after {TEST_START}: the test years are "
                             "held out until the freeze")
        return
    if end > VAL_START:
        raise ValueError(f"window ends {end}, after {VAL_START}: validation and test "
                         "years are held out")


def to_days(dt64):
    """Days since EPOCH, as float."""
    return (np.asarray(dt64, "datetime64[s]") - EPOCH) / np.timedelta64(1, "D")


def from_days(days):
    """datetime64[s] from days since EPOCH."""
    return EPOCH + (np.asarray(days) * 86400).round().astype("timedelta64[s]")
