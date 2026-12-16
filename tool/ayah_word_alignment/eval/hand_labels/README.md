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

## Verifying in the app (testers)

Testers listed in the Remote Config key `app_recitation_beta_uids` (and every debug build) see
**Settings → Timing lab (testers)**. The lab reads `_index.json` and each label from this folder
(raw GitHub, then jsDelivr). For each ayah the tester:

- plays the ayah, a word, a madd or a repeat;
- nudges edges by ±10 / ±40 ms;
- picks the madd length (only the lengths the rule allows);
- enters a name and switches on **Verified by ear**.

Edits are saved on the phone. The share button exports them as `noor-hand-labels/1` JSON.
To merge an export:

```bash
python eval/hand_labels.py import-app noor_hand_labels_<stamp>.json
```

Every label is validated (contiguous word indices, ordered spans, legal madd types and harakat,
and a labeller on verified labels). Invalid labels are reported, the command exits with 1 and
nothing is written for them. A draft never overwrites a verified file. `_index.json` is
rewritten after `draft` and `import-app`, or by hand with `python eval/hand_labels.py index`.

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
