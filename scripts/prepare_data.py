import argparse, json, pathlib, re
from datasets import Dataset, DatasetDict
from rich import print

RE_EOS = "\n\n"  # paragraph break as boundary

def read_raw(input_dir: pathlib.Path):
    texts = []
    for p in input_dir.rglob("*.txt"):
        texts.append(p.read_text(encoding="utf-8", errors="ignore"))
    for p in input_dir.rglob("*.jsonl"):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    if "text" in obj and isinstance(obj["text"], str):
                        texts.append(obj["text"])
                except json.JSONDecodeError:
                    continue
    return texts

def clean(t: str):
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\s+", " ", t).strip()
    return t

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=pathlib.Path, default=pathlib.Path("data/raw"))
    ap.add_argument("--output_dir", type=pathlib.Path, default=pathlib.Path("data/processed"))
    ap.add_argument("--min_chars", type=int, default=100)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    texts = [clean(t) for t in read_raw(args.input_dir) if len(t) >= args.min_chars]
    if not texts:
        # create tiny sample
        texts = [
            "This is a tiny sample dataset. It helps verify the pipeline runs end to end.",
            "Another short paragraph. Replace with your own corpus for real training.",
        ]
    ds = Dataset.from_dict({"text": texts})
    ds = ds.shuffle(seed=42)
    split = ds.train_test_split(test_size=0.05, seed=42)
    DatasetDict({"train": split["train"], "validation": split["test"]}).save_to_disk(str(args.output_dir))
    print(f"[green]Saved processed dataset to {args.output_dir}")

if __name__ == "__main__":
    main()
