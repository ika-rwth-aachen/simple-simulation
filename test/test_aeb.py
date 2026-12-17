import pytest

from simple_simulation.pilots.aeb import EmergencyBraking
from simple_simulation.traffic_situation import Neighbour

DT = 0.1
STAGE_1_STEPS = 4


def test_does_nothing_without_a_lead():
    assert EmergencyBraking(DT).update(30.0, None, 0.0) is None


def test_does_nothing_with_enough_time():
    # TTC 5 s, 2 m/s^2 are enough
    lead = Neighbour("lead", 50.0, 20.0)

    assert EmergencyBraking(DT).update(30.0, lead, 0.0) is None


@pytest.mark.parametrize(
    ("lead", "stage_2"),
    [
        # Needs 20 m/s^2
        (Neighbour("standing", 20.0, 0.0), -6.0),
        # Needs 5 m/s^2
        (Neighbour("moving", 5.0, 15.0), -5.5),
    ],
)
def test_brakes_in_two_stages(lead: Neighbour, stage_2: float):
    aeb = EmergencyBraking(DT)

    accelerations = [aeb.update(20.0, lead, 0.0) for _ in range(STAGE_1_STEPS + 1)]

    assert accelerations == pytest.approx([-4.0] * STAGE_1_STEPS + [stage_2])


def test_brakes_in_a_collision():
    aeb = EmergencyBraking(DT)
    overlapping = Neighbour("lead", -1.0, 15.0)

    accelerations = [
        aeb.update(20.0, overlapping, 0.0) for _ in range(STAGE_1_STEPS + 1)
    ]

    assert accelerations == [-4.0] * STAGE_1_STEPS + [-6.0]


def test_brakes_for_a_braking_lead():
    lead = Neighbour("lead", 20.0, 20.0)

    assert EmergencyBraking(DT).update(20.0, lead, 0.0) is None
    assert EmergencyBraking(DT).update(20.0, lead, -8.0) == -4.0


def test_stops_when_the_lead_drives_away():
    aeb = EmergencyBraking(DT)
    aeb.update(20.0, Neighbour("lead", 5.0, 15.0), 0.0)

    # As fast as the ego is not enough
    assert aeb.update(15.0, Neighbour("lead", 5.0, 15.0), 1.0) is not None
    assert aeb.update(15.0, Neighbour("lead", 5.0, 16.0), 1.0) is None


def test_starts_again_with_stage_1():
    aeb = EmergencyBraking(DT)
    lead = Neighbour("lead", 20.0, 0.0)
    for _ in range(STAGE_1_STEPS + 1):
        aeb.update(20.0, lead, 0.0)

    aeb.update(20.0, None, 0.0)

    assert aeb.update(20.0, lead, 0.0) == -4.0
