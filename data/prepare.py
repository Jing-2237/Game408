"""Validate or selectively download multimodal JSONL and referenced images."""
import argparse
import json
from training.dataset import load_training_split


def prepare_dataset(source_manifest, split="train", *, revision=None, subdir=None,
                    limit=None, check_images=False):
    source, examples = load_training_split(source_manifest, split, revision=revision,
                                           subdir=subdir, limit=limit)
    assets = {
        block["image"]
        for item in examples for msg in item.context if isinstance(msg["content"], list)
        for block in msg["content"] if block.get("type") == "image" and "image" in block
    }
    if check_images:
        from PIL import Image

        for asset in sorted(assets):
            with Image.open(source.file(asset)) as image:
                image.verify()
    return {"decisions": len(examples), "games": len({x.game for x in examples if x.game}),
            "referenced_images": len(assets), "verified_images": check_images}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision")
    parser.add_argument("--subdir")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-images", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare_dataset(args.data, args.split, revision=args.revision,
                                     subdir=args.subdir, limit=args.limit,
                                     check_images=args.check_images), indent=2))


if __name__ == "__main__":
    main()
