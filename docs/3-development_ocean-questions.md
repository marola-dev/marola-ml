# Ocean Questions for marola-gpt

Use the local evaluation to compare the pinned Muse Glimmer checkpoint with a published
or experimental LoRA adapter. The default question set comes from the pinned app resources.
The scorer matches the app's accent-insensitive keyword-group coverage. It scores only
the assistant's final reply. An answer that never reaches the user gets zero coverage.

In the Muse Glimmer environment from the [README](../README.md#building-marola-gpt):

```bash
mkdir -p .tmp/ocean-eval
just marola-gpt-eval --out .tmp/ocean-eval/plain-ocean.json
just marola-gpt-eval --version 0.3.0 --out .tmp/ocean-eval/v0.3.0-ocean.json
python3 sea/eval_ocean.py --compare .tmp/ocean-eval/{plain,v0.3.0}-ocean.json
```

Each JSON report includes the question and adapter digests, base revision, runtime,
decoding parameters, answers, question-level scores, and token-limit flags. Reuse the
same question file, batch size, and decoding settings for all arms. The chat template
uses low reasoning effort and a fixed date. Keyword coverage measures whether a reply
mentions expected terms. A reply can get full coverage and still be inaccurate.

## Experimental QA training

The QA dataset in `sea/eval_data/ocean_qa.json` cites one corpus note per example.
The experiment uses the [curated corpus revision](https://github.com/marola-dev/marola-corpus/commit/ecb1e91612f911eebfc3da0900e947cf8814b5bd)
from [marola-corpus PR 50](https://github.com/marola-dev/marola-corpus/pull/50).
Use that checkout’s corpus directory with `--corpus`. The trainer checks that each cited file exists, masks the
question and system prompt from the loss, and selects the checkpoint on the dataset's
validation split. The separate `ocean_heldout.json` test set contains eight questions,
four about curated topics and four general ocean questions.

```bash
just marola-gpt-train --device cuda --qa sea/eval_data/ocean_qa.json \
  --corpus ../marola-corpus/knowledge --block 256 --steps 36 --eval-every 12 \
  --lr 0.00008 --out .tmp/ocean-eval/candidate
just marola-gpt-eval --adapter .tmp/ocean-eval/candidate \
  --out .tmp/ocean-eval/candidate-ocean.json
just marola-gpt-eval --adapter .tmp/ocean-eval/candidate \
  --questions sea/eval_data/ocean_heldout.json --out .tmp/ocean-eval/candidate-heldout.json
```

Run the plain and published adapters on the held-out questions with the same
`--questions` argument. Review the generated replies for accuracy, completeness and
safety before promoting an adapter, especially where keyword scores disagree with
the written answer.

## First run on piabrota3

The three arms used the same Muse Glimmer base revision on the RTX 4090, greedy
decoding, batches of four, and a 160-token output limit. The candidate was trained
from the plain base on 18 bilingual examples and selected on six separate validation
examples. The best validation checkpoint was step 36 with loss 1.3368, compared with
2.6121 before training under the same QA objective. PyTorch reserved 19.92 GiB at peak.

| Adapter | Ocean Questions (22) | In corpus (10) | General (12) | No final answer | Hit token limit | Held-out (8) |
|---|---:|---:|---:|---:|---:|---:|
| Plain Muse Glimmer | 77.3% | 53.3% | 97.2% | 2 | 15 | 95.8% |
| marola-gpt v0.3.0 | 78.8% | 53.3% | 100.0% | 3 | 15 | 75.0% |
| QA candidate | 80.3% | 65.0% | 93.1% | 0 | 0 | 95.8% |

The QA candidate returned an answer to every Ocean Question and used 653 generated tokens,
compared with 3,351 for v0.3.0, including reasoning tokens. Its gains on corpus questions
came with lower general coverage. It also gave an incorrect interpretation of the
`PRÓPRIA` bathing-water label and omitted upwelling from the coastal cooling answer,
despite earning partial credit on the latter. These results support keeping the candidate
experimental and checking answer quality before promoting a release.

Reproduction pins:

- Published adapter commit `8dc30a75cd1d8f23b358cf6d8346ae0bacd260d8`.
- Pinned Ocean Questions SHA-256 `b278052aae7becc6c665843bf0ab9f8cc2ae45c6ec80002a21f3cd4ed02c4de2`.
- Held-out questions SHA-256 `0aa57f68776336784c4c6ce2c20d9c9bc4628d13023090bfc26977fb6a1bd73d`.
- Candidate adapter SHA-256 `4dd87ec22e79a6af873640d856c1ede97e589069819ee5c13fe91255bcbee7fb`.
