"""Frozen robustness inputs, reproducible generation and training-only audits."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import unicodedata

from src.final_models import ROOT, CHECKPOINTS
from src.emotion_data import DATASET_CONFIG, DATASET_ID, DATASET_REVISION
from src.inference import load_classifier, load_neural_model
from src.text_input import UNK_ID, tokenize

DATA = ROOT / "robustness_data"
CONFIG = ROOT / "configs/robustness.json"
OUTPUT = ROOT / "results/robustness"
LABELS = ("sadness", "joy", "love", "anger", "fear", "surprise")
DATA_SEED = 42
CONTEXTS = [
    ("Alex", "painting the fence"), ("Sam", "playing chess"),
    ("Jamie", "planting tomatoes"), ("Robin", "washing the car"),
    ("Drew", "moving furniture"), ("Taylor", "sorting books"),
    ("Morgan", "building shelves"), ("Casey", "making soup"),
]
WORDS = "dont don't not hate like jogging critic criticism relieved supports anyway".split()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def source_rows(name):
    for line in (DATA / name).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            yield line.split("|")


def write_csv(name, rows):
    with (DATA / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def challenge_rows():
    for index, fields in enumerate(source_rows("challenge_sources.txt"), 1):
        split, category = fields[:2]
        group = f"challenge-{index:03}"
        if len(fields) == 5:
            emotions, sentence, note = fields[2:]
            source = "observed_streamlit" if note.startswith("Observed diagnostic") else "manually_authored"
            yield dict(text=sentence, category=category, target_emotion="", secondary_emotions=emotions,
                       annotation_notes=note, split=split, group_id=group, source=source, variant="base")
            continue
        for target, sentence in zip(fields[2::2], fields[3::2]):
            yield dict(text=sentence, category=category, target_emotion=target, secondary_emotions="",
                       annotation_notes="Dominant emotion in context; paired contrast.",
                       split=split, group_id=group, source="manually_authored", variant="base")
            variant = re.sub(r"[.!?,]", "", sentence).replace("'", "").casefold()
            yield dict(text=variant, category="surface_variant", target_emotion=target,
                       secondary_emotions="", annotation_notes=f"Surface variant of {category} base.",
                       split=split, group_id=group, source="synthetic_variant", variant="surface")


def generate():
    challenge = list(challenge_rows())
    augmentation = []
    for index, (label, category, frame) in enumerate(source_rows("augmentation_frames.txt"), 1):
        for person, activity in CONTEXTS:
            augmentation.append(dict(text=frame.format(person=person, activity=activity),
                                     category=category, target_emotion=label,
                                     group_id=f"frame-{index:03}", source="synthetic_template"))
    random.Random(DATA_SEED).shuffle(augmentation)
    write_csv("challenge.csv", challenge)
    write_csv("augmentation.csv", augmentation)
    write_json(DATA / "manifest.json", {
        "generation_seed": DATA_SEED,
        "sha256": {name: sha256(DATA / name) for name in (
            "augmentation.csv", "challenge.csv", "augmentation_frames.txt", "challenge_sources.txt"
        )},
    })


def load_frozen():
    hashes = read_json(DATA / "manifest.json")["sha256"]
    for name, expected in hashes.items():
        if sha256(DATA / name) != expected:
            raise ValueError(f"Frozen dataset input changed: {name}")
    rows = read_csv("challenge.csv")
    development = [row for row in rows if row["split"] == "development"]
    evaluation = [row for row in rows if row["split"] == "evaluation"]
    if len(rows) != len(development) + len(evaluation):
        raise ValueError("Unrecognized challenge split")
    if {r["group_id"] for r in development} & {r["group_id"] for r in evaluation}:
        raise ValueError("Challenge group leakage")
    return read_csv("augmentation.csv"), development, evaluation, hashes


def official_splits():
    from datasets import load_dataset

    train, validation = load_dataset(DATASET_ID, DATASET_CONFIG, revision=DATASET_REVISION,
                                     split=["train", "validation"])
    if (len(train), len(validation)) != (16000, 2000):
        raise ValueError("Unexpected official split sizes")
    if any(tuple(split.features["label"].names) != LABELS for split in (train, validation)):
        raise ValueError("Unexpected official label order")
    return train, validation


def official_hashes(train, validation):
    hashes = {}
    for name, split in (("train", train), ("validation", validation)):
        digest = hashlib.sha256()
        for row in split:
            digest.update((json.dumps([row["text"], row["label"]], ensure_ascii=False)
                           + "\n").encode("utf-8"))
        hashes[f"official_{name}"] = digest.hexdigest()
    return hashes


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("'", "").replace("’", "")
    return " ".join(re.findall(r"\w+", text))


def token_details(encoder, text):
    words = tokenize(text, encoder.tokenizer)
    ids = encoder.encode(text).tolist()
    return {
        "tokens": words[:encoder.max_length], "ids": ids,
        "unknown_count": ids.count(UNK_ID), "truncated": max(0, len(words) - encoder.max_length),
    }


def audit(train, validation, augmentation, development, evaluation, encoder):
    texts = {
        "train": list(train["text"]), "validation": list(validation["text"]),
        "augmentation": [r["text"] for r in augmentation],
        "development": [r["text"] for r in development],
        "evaluation": [r["text"] for r in evaluation],
    }
    audit_counts = {}
    for transform in (str, normalize):
        sets = {name: {transform(sentence) for sentence in rows} for name, rows in texts.items()}
        audit_counts["exact" if transform is str else "normalized"] = {
            "within_augmentation": len(texts["augmentation"]) - len(sets["augmentation"]),
            **{f"augmentation_vs_{name}": len(sets["augmentation"] & sets[name])
               for name in ("train", "validation", "development", "evaluation")},
            "development_vs_evaluation": len(sets["development"] & sets["evaluation"]),
            "validation_vs_evaluation": len(sets["validation"] & sets["evaluation"]),
            "train_vs_evaluation": len(sets["train"] & sets["evaluation"]),
        }
    if any(audit_counts["normalized"].values()):
        raise ValueError(f"Data overlap found: {audit_counts}")
    coverage = {}
    for name in ("augmentation", "development", "evaluation"):
        ids = [encoder.encode(sentence).tolist() for sentence in texts[name]]
        tokens = sum(map(len, ids))
        unknown = sum(sequence.count(UNK_ID) for sequence in ids)
        coverage[name] = dict(tokens=tokens, unknown=unknown, unknown_rate=unknown / tokens)
    return dict(overlap=audit_counts, coverage=coverage,
                train_classes=dict(Counter(LABELS[i] for i in train["label"])),
                augmentation_classes=dict(Counter(r["target_emotion"] for r in augmentation)),
                augmentation_categories=dict(Counter(r["category"] for r in augmentation)),
                challenge={name: {
                    "rows": len(rows), "groups": len({r["group_id"] for r in rows}),
                    "categories": dict(Counter(r["category"] for r in rows)),
                    "targets": dict(Counter(r["target_emotion"] or "unscored" for r in rows)),
                    "normalized_surface_duplicates": len(rows) - len({
                        normalize(r["text"]) for r in rows
                    }),
                } for name, rows in (("development", development), ("evaluation", evaluation))})


def diagnose(train, encoder, development):
    predict = load_classifier(CHECKPOINTS["t14"])
    counts = {word: Counter() for word in WORDS}
    examples = defaultdict(list)
    for row in train:
        for word in set(tokenize(row["text"], encoder.tokenizer)).intersection(WORDS):
            label = LABELS[row["label"]]
            counts[word][label] += 1
            if len(examples[word]) < 3:
                examples[word].append({"label": label, "text": row["text"]})
    return {
        "words": {word: {
            "id": encoder.vocabulary.get(word, UNK_ID), "in_vocabulary": word in encoder.vocabulary,
            "training_document_counts": {label: counts[word][label] for label in LABELS},
            "training_examples": examples[word],
        } for word in WORDS},
        "observed": [{"text": row["text"], **token_details(encoder, row["text"]),
                      **predict(row["text"])} for row in development if row["source"] == "observed_streamlit"],
    }


if __name__ == "__main__":
    generate()
