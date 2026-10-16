"""Race-control message classification."""

from src.ingestion.race_control import _classify_event_type as classify


def test_chequered_flag_is_not_a_red_flag():
    # "CHEQUERED FLAG" contains the letters "RED FLAG"; it was labelled RED_FLAG in 158 of 188 events.
    assert classify("CHEQUERED FLAG", "Flag", "CHEQUERED") == "CHEQUERED_FLAG"
    assert classify("CHEQUERED FLAG", "Flag", None) == "CHEQUERED_FLAG"


def test_real_red_flags_still_red():
    assert classify("RED FLAG", "Flag", "RED") == "RED_FLAG"
    assert classify("RACE SUSPENDED", "Other", "RED") == "RED_FLAG"


def test_safety_car_and_vsc():
    assert classify("SAFETY CAR DEPLOYED", "SafetyCar", None) == "SAFETY_CAR"
    assert classify("VIRTUAL SAFETY CAR DEPLOYED", "SafetyCar", None) == "VIRTUAL_SAFETY_CAR"


def test_2026_short_vsc_messages_and_vsc_penalty_notices():
    assert classify("VSC DEPLOYED", "SafetyCar", None) == "VIRTUAL_SAFETY_CAR"
    assert classify("VSC ENDING", "SafetyCar", None) == "VIRTUAL_SAFETY_CAR"
    # a stewards' notice about a VSC infringement is not a deployment
    assert classify("FIA STEWARDS: 5 SECOND TIME PENALTY FOR CAR 5 (BOR) - VSC INFRINGEMENT", "Other", None) == "OTHER"
