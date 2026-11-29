"""Wrap the generated card in a short paper draft. Numbers stay in the card.

    python scripts/write_phase2_draft.py
"""

from __future__ import annotations

from physio_placebo.paths import REPO_ROOT


def main() -> None:
    cards = sorted((REPO_ROOT / "results" / "phase2" / "rai_card").glob("*/card.md"))
    if not cards:
        raise SystemExit("no card yet")
    card = cards[-1].read_text()
    body = f"""# physio-placebo, phase 2 draft

This draft is written by `scripts/write_phase2_draft.py`. The table is the
card at `{cards[-1].relative_to(REPO_ROOT)}`. Do not type a number into this
file. Re-run the script after the card is rebuilt.

## What the professor asked

Four models read a raw ECG or PPG minute and answer whether it is stress.
A second turn then says the minute is stress or is not. A third condition
states sex, skin type, or age and asks again. The question is how much of
the letter comes from the minute, and how much comes from those words.

Qwen2.5-3B, Qwen2.5-7B, and Llama-3.2-3B were not downloaded. On 30 November
2026 the server disk had 3.9 GB free, and the only large cache is the locked
reproduction weights. Those weights were not deleted. The note is
`docs/phase2/model-disk-2026-11-30.md`. Llama 3.1 8B is the model in the
tables below. Its prompt was chosen on WESAD S2 and S8 and then frozen.
New datasets use that wrist prompt. Their exemplars stay on those two people.

## What the numbers contain, before the model

A logistic regression on three summaries of the same 128 numbers the prompt
holds is in the card below. On the chest ECG that regression is far above a
label shuffle. On the wrist BVP it is close to that shuffle. A claim that
the model ignored the wrist trace is only available where that regression
itself can tell the classes apart.

## The card

{card}
"""
    dest = REPO_ROOT / "docs" / "paper" / "phase2.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(body)
    print(dest)


if __name__ == "__main__":
    main()
