"""Hotel booking constraints shared by saved hotel classifiers."""
import calendar
import numpy as np
import pandas as pd
from .input_validation import validate_frame, validate_required, reject, is_finite_number as number
from .logistic_inputs import prepare

MONTHS = {name: i for i, name in enumerate(calendar.month_name) if i}
GUESTS = ("Adults", "Children", "Babies")
COUNTS = {
    "LeadTime", "StaysInWeekNights", "StaysInWeekendNights", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "total_guests", "TotalOfSpecialRequests", *GUESTS,
}
TEXT = {"ArrivalDateMonth", "Country", "MarketSegment", "ReservedRoomType", "DepositType", "CustomerType"}
IDS = {"Agent", "Company"}


def validate_booking_rows(rows, fields):
    """Check booking semantics, then return the original pipeline's ordered input."""
    frame = validate_frame(rows)
    has_components = set(GUESTS).issubset(frame.columns)
    required = set(fields) - ({"total_guests"} if has_components else set())
    validate_required(frame, required)

    numeric = COUNTS | {"ArrivalDateYear", "ArrivalDateDayOfMonth"}
    for name in sorted(numeric.intersection(frame.columns)):
        values = frame[name]
        valid = values.map(lambda v: number(v) and v == int(v) and v >= 0)
        reject(frame, values.notna() & ~valid, f"{name} must be a finite non-negative integer or null.")
        frame[name] = pd.to_numeric(values)
    for name in sorted((TEXT | IDS).intersection(frame.columns)):
        values = frame[name]
        valid = values.map(lambda v: (isinstance(v, str) and bool(v.strip())) or
                           (name in IDS and number(v) and v == int(v) and v >= 0))
        reject(frame, values.notna() & ~valid,
               f"{name} must be non-empty text{' or a finite non-negative numeric ID' if name in IDS else ''}, or null.")
        if name in TEXT:
            frame[name] = values.astype(object).where(values.notna(), np.nan)

    if "ArrivalDateMonth" in frame:
        month = frame.ArrivalDateMonth.map(MONTHS)
        reject(frame, frame.ArrivalDateMonth.notna() & month.isna(),
               "ArrivalDateMonth must be a full English month name, such as June, or null.")
    year = frame.get("ArrivalDateYear", pd.Series(np.nan, index=frame.index))
    reject(frame, year.notna() & ~year.between(1, 9999), "ArrivalDateYear must be between 1 and 9999.")
    if {"ArrivalDateMonth", "ArrivalDateDayOfMonth"}.issubset(frame.columns):
        day = frame.ArrivalDateDayOfMonth
        reject(frame, day.notna() & ~day.between(1, 31), "ArrivalDateDayOfMonth must be between 1 and 31.")
        complete = month.notna() & day.notna()
        impossible = pd.Series(False, index=frame.index)
        impossible.loc[complete] = [
            d > calendar.monthrange(int(y), int(m))[1]
            for y, m, d in zip(year[complete].fillna(2000), month[complete], day[complete])
        ]
        reject(frame, impossible, "Arrival date does not exist in the specified month and year.")
    if has_components:
        components = frame[list(GUESTS)]
        derived = components.sum(axis=1, min_count=1)
        if "total_guests" not in frame:
            frame["total_guests"] = derived
        else:
            provided = frame.total_guests
            reject(frame, components.notna().all(axis=1) & provided.notna() & provided.ne(derived),
                   "total_guests must match Adults + Children + Babies when all counts are supplied.")
            # A supplied null remains missing, so the original imputer still handles it.
    if "total_guests" in frame:
        reject(frame, frame.total_guests.eq(0), "A booking must have at least one guest.")
    if {"StaysInWeekendNights", "StaysInWeekNights"}.issubset(frame.columns):
        reject(frame, frame.StaysInWeekendNights.eq(0) & frame.StaysInWeekNights.eq(0),
               "A booking must contain at least one night when both stay counts are supplied.")
    return prepare(frame, fields)


