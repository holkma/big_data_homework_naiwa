"""Verify a locally trained team emotion classifier survives a joblib round trip."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from config import MODELS
from src.emotion_model import score


def verify_roundtrip(model) -> dict:
    examples = pd.DataFrame({"title": [
        "公司拟回购股份并提高现金分红",
        "公司收到监管处罚决定书",
        "公司发布年度股东大会通知",
    ]})
    columns = ["sentiment", "p_neg", "p_neu", "p_pos", "score"]
    expected = score(examples, model=model)[columns]
    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "emotion_roundtrip.joblib"
        joblib.dump(model, artifact)
        reloaded = joblib.load(artifact)
        actual = score(examples, model=reloaded)[columns]
    pd.testing.assert_frame_equal(expected, actual, check_exact=True)
    return {"match": True, "predictions": actual.round(6).to_dict(orient="records")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODELS / "emotion_clf.joblib",
                        help="A trusted joblib produced locally by the team's emotion_model.py")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Train the team emotion classifier first. Model file missing: {args.model.name}")
    result = verify_roundtrip(joblib.load(args.model))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
