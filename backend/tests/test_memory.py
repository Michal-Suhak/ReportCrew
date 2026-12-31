import logging

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from app.graph.memory import SERIALIZER
from app.rag.store import SearchHit

HIT = SearchHit("kghm.pdf", 9, "Profit for the period 2 788", 0.9, "KGHM 2024", "Equity", 1)


def unregistered_type_logs(serializer: JsonPlusSerializer, caplog) -> list[str]:
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert serializer.loads_typed(serializer.dumps_typed([HIT])) == [HIT]
    return [r.message for r in caplog.records if "unregistered type" in r.message]


def test_saved_sources_are_read_back_as_allowed_search_hits(caplog):
    # LangGraph logs (and will later refuse) types in a checkpoint that are not allowed.
    assert unregistered_type_logs(JsonPlusSerializer(), caplog)
    assert unregistered_type_logs(SERIALIZER, caplog) == []
