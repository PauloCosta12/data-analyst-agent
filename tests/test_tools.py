import pytest
from mistralai import agents

import main

CSV_CONTENT = """product,category,region,units,price
A,fruit,nord,10,2.5
B,legume,nord,5,1.0
C,fruit,sud,20,3.0
D,legume,sud,8,1.5
E,fruit,nord,7,2.0
"""

CSV_SEMICOLON = """product;category;units
A;fruit;10
B;legume;5
"""


@pytest.fixture(autouse=True)
def datasets_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATASETS_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def dataset_id():
    return main.load_dataset(csv_content=CSV_CONTENT, source_name="test.csv")["dataset_id"]


def test_load_dataset(dataset_id):
    result = main.load_dataset(csv_content=CSV_CONTENT, source_name="test.csv")
    assert result["source_name"] == "test.csv"
    assert result["rows"] == 5
    assert result["columns"] == ["product", "category", "region", "units", "price"]
    assert len(result["preview"]) == 5
    assert result["preview"][0]["product"] == "A"
    assert len(dataset_id) == 32


def test_load_dataset_sniffs_semicolon():
    result = main.load_dataset(csv_content=CSV_SEMICOLON)
    assert result["rows"] == 2
    assert result["columns"] == ["product", "category", "units"]


def test_load_dataset_empty_content():
    with pytest.raises(agents.ToolError):
        main.load_dataset(csv_content="   ")


def test_describe_columns(dataset_id):
    description = {c["column"]: c for c in main.describe_columns(dataset_id)}
    units = description["units"]
    assert units["non_null"] == 5
    assert units["nulls"] == 0
    assert units["min"] == 5
    assert units["max"] == 20
    category = description["category"]
    assert category["unique"] == 2
    assert set(category["examples"]) == {"fruit", "legume"}


def test_filter_rows_eq(dataset_id):
    result = main.filter_rows(dataset_id, column="category", operator="eq", value="fruit")
    assert result["total_rows"] == 3
    assert {r["product"] for r in result["rows"]} == {"A", "C", "E"}


def test_filter_rows_numeric_comparison(dataset_id):
    result = main.filter_rows(dataset_id, column="units", operator="gt", value="8")
    assert result["total_rows"] == 2
    assert {r["product"] for r in result["rows"]} == {"A", "C"}


def test_filter_rows_contains_case_insensitive(dataset_id):
    result = main.filter_rows(dataset_id, column="region", operator="contains", value="NOR")
    assert result["total_rows"] == 3


def test_filter_rows_unknown_column(dataset_id):
    with pytest.raises(agents.ToolError):
        main.filter_rows(dataset_id, column="inconnu", operator="eq", value="x")


def test_filter_rows_unknown_operator(dataset_id):
    with pytest.raises(agents.ToolError):
        main.filter_rows(dataset_id, column="category", operator="approx", value="fruit")


def test_aggregate_count_by_group(dataset_id):
    result = main.aggregate_by_group(dataset_id, group_by="category")
    assert result["total_groups"] == 2
    assert result["groups"][0] == {"group": "fruit", "value": 3}
    assert result["groups"][1] == {"group": "legume", "value": 2}


def test_aggregate_sum_by_group(dataset_id):
    result = main.aggregate_by_group(
        dataset_id, group_by="region", agg_column="units", agg_function="sum"
    )
    assert result["groups"][0] == {"group": "sud", "value": 28}
    assert result["groups"][1] == {"group": "nord", "value": 22}


def test_aggregate_mean_by_group(dataset_id):
    result = main.aggregate_by_group(
        dataset_id, group_by="category", agg_column="price", agg_function="mean"
    )
    values = {g["group"]: g["value"] for g in result["groups"]}
    assert values["fruit"] == pytest.approx(2.5)
    assert values["legume"] == pytest.approx(1.25)


def test_aggregate_unknown_group_column(dataset_id):
    with pytest.raises(agents.ToolError):
        main.aggregate_by_group(dataset_id, group_by="inconnu")


def test_aggregate_non_numeric_column(dataset_id):
    with pytest.raises(agents.ToolError):
        main.aggregate_by_group(
            dataset_id, group_by="region", agg_column="product", agg_function="sum"
        )


def test_unknown_dataset():
    with pytest.raises(agents.ToolError):
        main.describe_columns("0" * 32)
