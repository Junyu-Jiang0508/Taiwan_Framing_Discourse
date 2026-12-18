"""Write the Simplified-character display copies the app reads, so the deployed app needs no converter.

    python3 build_display_zhs.py      # needs opencc-python-reimplemented locally

Outputs (next to this script):
    display_zhs.csv                       id, sentence_zhs  (one row per corpus row)
    codebooks/<codebook>_zhs.csv          the two codebooks with text columns converted

OpenCC tw2s converts character by character and does not substitute vocabulary.
The corpus and codebook files themselves are not changed. Re-run after editing either of them.
"""
import html
import os

import pandas as pd
from opencc import OpenCC

BASE = os.path.dirname(os.path.abspath(__file__))
CODEBOOKS = ["01_annotation_guide_label1_v9.1.csv", "02_annotation_guide_label2_v10.1.csv"]
cc = OpenCC("tw2s")


def conv(s):
    return cc.convert(s) if isinstance(s, str) else s


def main():
    corpus = pd.read_csv(os.path.join(BASE, "label1_set_v2.csv"), dtype={"id": "Int64"})
    out = pd.DataFrame({"id": corpus["id"],
                        "sentence_zhs": corpus["sentence"].map(lambda s: conv(html.unescape(s)) if isinstance(s, str) else s)})
    out.to_csv(os.path.join(BASE, "display_zhs.csv"), index=False, encoding="utf-8")
    print("display_zhs.csv", len(out))
    for name in CODEBOOKS:
        df = pd.read_csv(os.path.join(BASE, "codebooks", name))
        for col in df.columns:
            if col != "label_id" and (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
                df[col] = df[col].map(conv)
        dst = os.path.join(BASE, "codebooks", name.replace(".csv", "_zhs.csv"))
        df.to_csv(dst, index=False, encoding="utf-8")
        print(os.path.relpath(dst, BASE), len(df))


if __name__ == "__main__":
    main()
