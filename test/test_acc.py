import pytest

from simple_simulation.pilots.acc import AdaptiveCruiseControl
from simple_simulation.traffic_situation import Neighbour, TrafficSituation

SPEED_LIMIT = 30.0


def situation(ego_v: float, **neighbours: Neighbour) -> TrafficSituation:
    return TrafficSituation(ego_v=ego_v, lanelet_id=1000, **neighbours)


def test_drives_at_the_speed_limit_without_a_lead():
    target = AdaptiveCruiseControl().update(situation(25.0), SPEED_LIMIT)

    assert target.velocity == SPEED_LIMIT
    assert target.lead is None


@pytest.mark.parametrize(("left_v", "velocity"), [(22.0, 22.0), (35.0, 30.0)])
def test_does_not_undertake(left_v: float, velocity: float):
    left_lead = Neighbour("left", 50.0, left_v)

    target = AdaptiveCruiseControl().update(
        situation(25.0, left_lead=left_lead), SPEED_LIMIT
    )

    assert target.velocity == velocity


def test_keeps_the_timegap_to_a_slower_lead_from_the_start():
    lead = Neighbour("lead", 100.0, 20.0)

    target = AdaptiveCruiseControl().update(situation(25.0, lead=lead), SPEED_LIMIT)

    assert target.lead == lead


def test_lets_a_faster_lead_go():
    lead = Neighbour("lead", 100.0, 35.0)

    target = AdaptiveCruiseControl().update(situation(25.0, lead=lead), SPEED_LIMIT)

    assert target.lead is None


@pytest.mark.parametrize(
    ("gap", "ego_v", "is_kept"),
    [(40.0, 31.0, True), (80.0, 31.0, False), (40.0, 29.0, False)],
)
def test_new_lead_counts_if_the_ego_is_too_close_and_too_fast(
    gap: float, ego_v: float, is_kept: bool
):
    acc = AdaptiveCruiseControl()
    acc.update(situation(ego_v), SPEED_LIMIT)
    lead = Neighbour("lead", gap, 20.0)

    target = acc.update(situation(ego_v, lead=lead), SPEED_LIMIT)

    assert target.lead == (lead if is_kept else None)


def test_min_timegap_contains_a_fixed_distance():
    acc = AdaptiveCruiseControl()

    assert acc.min_timegap(30.0) == pytest.approx(1.7)
    assert acc.min_timegap(0.0) == pytest.approx(1.6)
