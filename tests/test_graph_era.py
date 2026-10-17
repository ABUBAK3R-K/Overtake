"""The GNN's overtaking-aid edge feature comes from the era profile."""

from src.preprocessing.graph import build_race_graph_from_state, edge_to_features
from src.simulation.state import RaceState


def _state(race_id):
    return RaceState(
        race_id=race_id, lap=10, positions={"AAA": 1, "BBB": 2, "CCC": 3},
        gaps={"AAA": 0.0, "BBB": 0.8, "CCC": 5.0},
        tyres={d: ("MEDIUM", 8) for d in "AAA BBB CCC".split()}, safety_car=False, total_laps=50,
    )


def _edge(graph, a, b):
    return next(attr for (x, y, attr) in graph.edges if (x, y) == (a, b))


def test_edges_carry_the_era_channel_and_aid_flag():
    old = _edge(build_race_graph_from_state(_state("2024_bahrain")), "AAA", "BBB")
    new = _edge(build_race_graph_from_state(_state("2026_bahrain")), "AAA", "BBB")
    assert old["era_channel"] == 0.0 and new["era_channel"] == 1.0
    assert old["aid_range"] is True and new["aid_range"] is True      # 0.8 s gap, inside 1.0 s in both eras
    assert old["drs_range"] is True                                    # old key unchanged for older callers


def test_edge_vector_separates_the_two_mechanisms():
    old = build_race_graph_from_state(_state("2024_bahrain"))
    new = build_race_graph_from_state(_state("2026_bahrain"))
    f_old, f_new = edge_to_features(_edge(old, "AAA", "BBB")), edge_to_features(_edge(new, "AAA", "BBB"))
    assert f_old[:-1] == f_new[:-1] and f_old[-1] != f_new[-1]
