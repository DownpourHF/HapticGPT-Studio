"""Download and verify the small pinned checkpoints and T5 assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_phase1 import content_id, fetch

SOUND = ("https://media.githubusercontent.com/media/Iris1215/Sound2Hap/"
         "b37ee9752c1758a29f31bb29aece1e4f0eba1cf8/Sound2Hap_Models")
HAPTICGEN = ("https://huggingface.co/HapticGen/HapticGen-Weights/resolve/"
             "2a01d19f038c02da8cb6c69fb92d304d2ef35668")
T5 = "https://huggingface.co/google-t5/t5-large/resolve/150ebc2c4b72291e770f58e6057481c8d2ed331a"
SHA256 = (
    (f"{SOUND}/best_model1.pth", "sound2hap/best_model1.pth", "cbb17a6b115318a760847e13e4aee8785440459d506e9e9707c45bd040ce4547"),
    (f"{SOUND}/best_model2.pth", "sound2hap/best_model2.pth", "7247705c5296462515a0f724568fd538a97b16c1c375ae46e8fce101ee131bcd"),
    ("https://dl.fbaipublicfiles.com/encodec/v0/encodec_24khz-d7cc33bc.th", "sound2hap/encodec_24khz-d7cc33bc.th",
     "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"),
    (f"{HAPTICGEN}/compression_state_dict.bin", "hapticgen/compression_state_dict.bin",
     "7fbe4371919c5a0584ae540ba00f6a88e25990529eb573b57b5e943c06bdb2aa"),
    (f"{T5}/config.json", "t5-large/config.json", "3ae9083d31e82430ac5ffaf87af48e4a39758c8911d33837b0d01d423fc50eeb"),
    (f"{T5}/spiece.model", "t5-large/spiece.model", "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    (f"{T5}/tokenizer.json", "t5-large/tokenizer.json", "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"),
)


def get(item):
    url, path, expected = item
    fetch(url, Path("weights") / path, lambda file: content_id(file) == expected)
    print(f"verified {path} {expected}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("sound2hap", "hapticgen", "all"), default="all")
    selection = parser.parse_args().model
    items = [item for item in SHA256 if selection == "all" or
             (item[1].startswith("sound2hap/") == (selection == "sound2hap"))]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(get, items))
