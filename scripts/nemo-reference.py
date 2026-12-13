#!/usr/bin/env python3
"""NeMo's reference for crates/nemotron-asr/tests/reference.rs: the intermediate tensors
and the greedy transcription of each WAV file, from NeMo itself.

    reference.py MODEL.nemo OUT_DIR LANG WAV...

writes OUT_DIR/NAME.safetensors and OUT_DIR/NAME.json per file. Needs NeMo with its ASR
extras (`pip install "nemo_toolkit[asr]"`, NeMo 3.1 for this model) and 16 kHz mono WAVs.
"""
import json, sys
from pathlib import Path
import soundfile as sf
import torch
from safetensors.torch import save_file
import nemo.collections.asr as nemo_asr

model_path, out_dir, lang, wavs = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
out_dir.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)
model = nemo_asr.models.ASRModel.restore_from(model_path, map_location="cpu")
model.eval()
enc = model.encoder
print("att_context_size:", enc.att_context_size, "style:", enc.att_context_style, file=sys.stderr)
prompt_id = model.cfg.model_defaults.prompt_dictionary[lang]

for wav in wavs:
    audio, sr = sf.read(wav, dtype="float32")
    assert sr == 16000 and audio.ndim == 1
    cap = {}
    # Copies: the subsampling's ReLU is one in-place module used three times.
    hooks = [enc.pre_encode.register_forward_hook(lambda m, i, o: cap.__setitem__("pre_encode", o[0].clone()))]
    for n, layer in enumerate(enc.pre_encode.conv):
        if isinstance(layer, torch.nn.Conv2d):
            hooks.append(layer.register_forward_hook(
                lambda m, i, o, n=n: cap.__setitem__(f"pre_encode.conv.{n}", o.clone())))
    for n, layer in enumerate(enc.layers):
        hooks.append(layer.register_forward_hook(lambda m, i, o, n=n: cap.__setitem__(f"layer.{n}", o.clone())))
    sig = torch.from_numpy(audio)[None]
    length = torch.tensor([audio.shape[0]])
    feats, feat_len = model.preprocessor(input_signal=sig, length=length)
    encoded, enc_len = model.forward(processed_signal=feats, processed_signal_length=feat_len,
                                     prompt_indices=torch.tensor([prompt_id]))
    for h in hooks:
        h.remove()
    hyp = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=encoded, encoded_lengths=enc_len,
                                                         return_hypotheses=True)[0]
    tokens = [int(t) for t in hyp.y_sequence]
    text = hyp.text if isinstance(hyp.text, str) else model.tokenizer.ids_to_text(tokens)
    tensors = {"audio": sig[0], "features": feats[0], "encoded": encoded[0]}
    tensors.update({k: v[0].contiguous() for k, v in cap.items()})
    name = Path(wav).stem
    save_file({k: v.float().contiguous() for k, v in tensors.items()}, out_dir / f"{name}.safetensors")
    meta = {"lang": lang, "prompt_id": prompt_id, "feature_len": int(feat_len[0]), "encoded_len": int(enc_len[0]),
            "tokens": tokens, "text": text}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"{name}: {text}")
