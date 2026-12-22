"""Where experiment records are read and written.

Every default path in the experiment scripts is under one results root: the environment variable RHPLAN_RESULTS if
set, otherwise results/ at the repository root.
"""
import os

RESULTS = os.path.abspath(os.environ.get(
    "RHPLAN_RESULTS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")))


def results(*parts):
    return os.path.join(RESULTS, *parts)
