# Split-LexKV v1

This directory is a small, public-facing reference implementation of the
Split-LexKV v1 memory layout. It is intended to make the design and the cache
wire format easy to inspect. It does not include model weights, MovieLens
data, training logs, private experiment outputs, or any confirmation-set
material.

## Design

Split-LexKV separates a long history into a recent raw-text path and older
lexical blocks.

* The recent window is encoded as ordinary prompt text.
* Older blocks keep low-layer key/value tensors for direct reading.
* The upper layers keep a compact semantic state for each retained lexical
  position.
* Keys are stored before rotary position encoding. Original logical positions
  are retained when a block is packed or edited.
* A complete item-ID ledger is kept separately by the serving system and can
  be used to remove already-seen items before constrained decoding.

The v1 model has a fixed block layout and a fixed low-layer cut. It has no
learned block selector, dynamic boundary, candidate gate, or edit-specific
training objective. Those are separate research ideas and are intentionally
outside this package.

## Reference implementation

The code under `src/split_lexkv_v1` is framework-light. It demonstrates the
layout, INT4-style group quantization, block serialization, and the
layer-specific attention mask used when reading low-layer KV. The model
backbone and title-tree decoder remain integration points because they depend
on the host model and tokenizer.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
pytest -q
python examples/toy_roundtrip.py
```

## Integrating a decoder

1. Build the recent prompt and the fixed older blocks.
2. Run the host transformer on each block and collect K/V before RoPE.
3. Store the low-layer K/V and the upper-layer semantic state with
   `pack_block`.
4. At generation time, decode the blocks and provide them as a fixed prefix.
5. Apply `low_layer_attention_mask` only to the low layers. Keep the original
   position anchors in the RoPE call.
6. Apply the application-specific title-tree or item-level seen mask after
   the full vocabulary log-softmax, before beam expansion.

The example uses random tensors and therefore is a format test, not a quality
benchmark. A real benchmark must report the model checkpoint, tokenizer,
candidate protocol, seen-mask definition, and storage accounting separately.

## Reproducibility and scope

This public snapshot is a cleaned reference package. It is not a drop-in copy
of the private ML-1M-Time experiment runner. Private paths, checkpoints,
datasets, result tables, and sealed evaluations are deliberately omitted.
Choose and add a repository license before publishing this directory.
