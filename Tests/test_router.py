from app.router import RouterOutput


def test_router_output_validation():
    """Test that RouterOutput validates correctly."""
    # Valid output
    data = {
        "mode": "hybrid",
        "entities": ["Premium Plan", "Priority Support"],
        "top_k": 5,
        "max_hops": 2,
    }
    output = RouterOutput(**data)
    assert output.mode == "hybrid"
    assert output.entities == ["Premium Plan", "Priority Support"]
    assert output.top_k == 5
    assert output.max_hops == 2

    # Default values
    output2 = RouterOutput(mode="vector")
    assert output2.mode == "vector"
    assert output2.top_k == 5
    assert output2.max_hops == 2

    # Invalid mode should fail
    try:
        RouterOutput(mode="invalid")
        assert False, "Should have raised validation error"
    except Exception:
        pass


def test_router_output_deserialization():
    """Test RouterOutput can be parsed from JSON."""
    import json
    json_str = '{"mode": "graph", "entities": ["Plan"], "top_k": 3, "max_hops": 1}'
    output = RouterOutput(**json.loads(json_str))
    assert output.mode == "graph"
    assert output.entities == ["Plan"]
    assert output.top_k == 3
    assert output.max_hops == 1