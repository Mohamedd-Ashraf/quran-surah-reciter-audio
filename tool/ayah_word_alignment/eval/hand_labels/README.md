# Hand-labelled reference set (E3)

51 ayahs across 3 reciters (ar.husary, ar.minshawi, ar.alafasy, 17 each). They were chosen by
`hand_labels.py draft` to cover:

- **Repeats**: 7 ayahs where the reciter re-reads words after a waqf.
- **Mid-ayah stops**: 15 ayahs.
- **Every madd type**: tabii, badal, munfasil, muttasil, 'arid, lin, lazim.

## Status: all files are `draft`

The drafts are pre-filled. Word edges come from quran.com segments, and madd type and harakat
come from the v2 engine. **They are not ground truth until someone has checked them by ear.**
`evaluate.py --hand` and `release_gate.py` ignore drafts. Until at least 30 labels are
`verified`, the release gate falls back to the quran.com reference timings and prints a warning.

## Verifying one label

```bash
cd tool/ayah_word_alignment
python eval/hand_labels.py export eval/hand_labels/ar.husary/2_14.json /tmp/lab
# Download the audio (audioUrl in the JSON) and open it in Audacity.
# Use File > Import > Labels for /tmp/lab/2_14_words.txt and /tmp/lab/2_14_madd.txt.
# Fix every boundary. A re-read word gets a second label with the same name (w3, w3).
# Madd labels are word.cluster:type:harakat (e.g. 3.2:munfasil:4).
# Then use File > Export > Labels for each track and import the result:
python eval/hand_labels.py import eval/hand_labels/ar.husary/2_14.json \
    /tmp/lab/2_14_words.txt /tmp/lab/2_14_madd.txt --labeller "<name>"
```

Importing marks the label `verified`. Re-running `draft` never overwrites a verified file.

## Scoring and gating

```bash
python eval/evaluate.py --hand --pred <root>          # <root>/<reciterId>/<s>/<a>.json
python eval/release_gate.py --candidate <v2 root> --baseline <v1 root> \
    --gold-dir eval_data/6 --gold-reciter ar.husary   # gold = fallback only
```

The gate fails when any of these is true:

- start-within-100 ms drops more than 1 point below the baseline.
- The mean start error is more than 5% worse than the baseline.
- Madd type accuracy is below 90%.
- Harakat accuracy within ±1 is below 75%.
