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
