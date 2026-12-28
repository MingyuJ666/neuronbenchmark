from pathlib import Path
from datasets import load_dataset


def main():
    data_dir = Path(__file__).resolve().parent / "benchmark" / "general" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(
        "HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True
    )
    ds.select_columns(["id", "text"]).take(20_000).to_parquet(
        str(data_dir / "fineweb.parquet")
    )


if __name__ == "__main__":
    main()
