"""Lookup lineups only for confident spawn recognition results."""

from .lineups import Lineup, LineupDatabase
from .recognition import RecognitionResult


def retrieve_lineups(
    database: LineupDatabase,
    result: RecognitionResult,
) -> tuple[Lineup, ...]:
    """Return lineups for a confident map/spawn result; otherwise return none."""
    if not result.confident or result.map_name is None or result.spawn_id is None:
        return ()
    return database.get_lineups(result.map_name, result.spawn_id)
