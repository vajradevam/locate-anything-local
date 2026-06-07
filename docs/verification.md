# Verification log

Empirical checks done on this machine (i7-1165G7 + Iris Xe, stock vs fork llama.cpp).

In the commands below, `$STOCK` is a stock `llama.cpp` checkout and `$LLAMA_CPP_DIR`
is the fork (the pipeline reads `$LLAMA_CPP_DIR` from the environment).

## 1. Stock llama.cpp: language model loads, vision tower does NOT

The GGUF language model reports `general.architecture = qwen2`, so stock
llama.cpp loads it fine. The mmproj reports `clip.projector_type = locateanything`,
which stock does **not** implement:

```
$ "$STOCK"/build/bin/llama-mtmd-cli -m LocateAnything-3B-Q4_K_M.gguf \
      --mmproj mmproj-LocateAnything-3B-BF16.gguf --image cats_remote.jpg -p "Locate the cats."
...
clip_init: failed to load model 'mmproj-LocateAnything-3B-BF16.gguf':
           load_hparams: unknown projector type: locateanything
mtmd_init_from_file: error: Failed to load CLIP model
Failed to load vision model
```

Grep confirms stock has no handler:
```
$ grep -rin "locateanything" "$STOCK"/tools/mtmd/   # -> (no matches)
```

Conclusion: stock llama.cpp cannot do grounding with this model. It needs the
fork `yuuko-eth/llama.cpp @ mtmd-grounders`, which adds the `locateanything`
projector. I built it into `$LLAMA_CPP_DIR` (CPU + Vulkan), leaving my stock
checkout untouched.

## 2. Fork CPU build: loads and grounds correctly

```
$ "$LLAMA_CPP_DIR"/build/bin/llama-mtmd-cli -m LocateAnything-3B-Q4_K_M.gguf \
      --mmproj mmproj-LocateAnything-3B-BF16.gguf --image cats_remote.jpg \
      -p "Locate the cats." --temp 0 -ngl 0
...
<ref>Locate the cats</ref><box><13><112><494><986></box><box><541><52><1000><776></box>
```

Two boxes, one per cat. Pixel-projected onto the 640x480 image they land exactly
on the two cats (see `../outputs/demos/cats_remote__box_cpu_Q4_K_M.jpg`).

## 3. Fork Vulkan build: same result, runs on the Iris Xe

```
$ "$LLAMA_CPP_DIR"/build-vulkan/bin/llama-mtmd-cli ... -ngl 99 -v
...
llama_prepare_model_devices: using device Vulkan0 (Intel(R) Iris(R) Xe Graphics (TGL GT2)) - 8879 MiB free
load_tensors: layer 0 assigned to device Vulkan0, is_swa = 0
... (all 36 layers assigned to Vulkan0) ...
<ref>Locate the cats</ref><box><13><112><494><986></box><box><541><52><1000><776></box>
```

Identical boxes (greedy decoding is deterministic across backends), all layers on
the GPU.

## 4. Special-token rendering

`llama-mtmd-cli` detokenises with `special = true` by default, so the structural
tokens (`<ref>`, `<box>`) and coordinate tokens (`<13>` ...) appear in the output
and we can parse them directly. (`llama-server` would need `--special` for the
same, per the model card.)

## 5. Python pipeline

`python -m locate --image data/cats_remote.jpg --phrase "the cats"` runs the
model, parses 2 boxes, denormalises to pixels, and writes an annotated JPG,
verified end-to-end.
