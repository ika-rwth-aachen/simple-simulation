from .dummy_pilot import DummyPilot
from .highway_pilot import HighwayPilot
from .pilot import Pilot

# Name in the configuration -> pilot
PILOTS = {"highway_pilot": HighwayPilot, "dummy_pilot": DummyPilot}
