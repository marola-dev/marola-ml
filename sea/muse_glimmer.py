"""The pinned 4-bit Muse Glimmer checkpoint for new marola-gpt adapters."""

BASE = "unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit"
REVISION = "1ee83f74e681580bb37c6ceb1fc6b08369ca0a0c"


def load(max_seq_length: int):
    from unsloth import FastModel

    return FastModel.from_pretrained(
        model_name=BASE,
        revision=REVISION,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        offload_embedding=True,
        offload_layers="auto",
    )
