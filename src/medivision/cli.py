import argparse
import json
import sys

from .predictor import Predictor, list_available_models, model_info


def main(argv=None):
    ap = argparse.ArgumentParser(prog="medivision", description="Pretrained models for medical images. For research only, not for diagnosis.")
    sub = ap.add_subparsers(dest="command", required=True)
    models = sub.add_parser("models", help="list the models")
    models.add_argument("--dataset")
    info = sub.add_parser("info", help="scores, preprocessing and limits of a model")
    info.add_argument("model")
    predict = sub.add_parser("predict", help="classify images")
    predict.add_argument("images", nargs="+")
    predict.add_argument("--dataset")
    predict.add_argument("--model")
    predict.add_argument("--top-k", type=int)
    predict.add_argument("--device")
    a = ap.parse_args(argv)
    try:
        if a.command == "models":
            for n in list_available_models(a.dataset):
                m = model_info(n)
                print(f"{n:36} {m['dataset']:14} {len(m['classes']):2} classes  {m['score']}")
        elif a.command == "info":
            print(json.dumps(model_info(a.model), indent=2))
        else:
            p = Predictor(dataset=a.dataset, model_name=a.model, device=a.device)
            for path in a.images:
                print(json.dumps({"image": path, **p.predict(path, a.top_k)}))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
