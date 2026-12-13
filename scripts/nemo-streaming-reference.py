"""NeMo reference for nemotron-asr-rs's streaming: the buffered (left, chunk, right) loop of
examples/asr/asr_chunked_inference/rnnt/speech_to_text_streaming_infer_rnnt.py, batch size 1.

usage: nemo-streaming-reference.py MODEL.nemo OUT_DIR LANG LEFT CHUNK RIGHT WAV...
(contexts in encoder frames of 80 ms)
"""
import json, sys
from pathlib import Path
import soundfile as sf
import torch
from omegaconf import open_dict
from safetensors.torch import save_file
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.streaming_utils import ContextSize, StreamingBatchedAudioBuffer
from nemo.collections.asr.parts.utils.rnnt_utils import batched_hyps_to_hypotheses

model_path, out_dir, lang = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
left, chunk, right = (int(x) for x in sys.argv[4:7])
wavs = sys.argv[7:]
out_dir.mkdir(parents=True, exist_ok=True)
torch.set_grad_enabled(False)
model = nemo_asr.models.ASRModel.restore_from(model_path, map_location="cpu")
model.eval()
model.preprocessor.featurizer.dither = 0.0
model.preprocessor.featurizer.pad_to = 0
decoding_cfg = model.cfg.decoding
with open_dict(decoding_cfg):
    decoding_cfg.strategy = "greedy_batch"
    decoding_cfg.greedy.loop_labels = True
    decoding_cfg.greedy.preserve_alignments = False
    decoding_cfg.fused_batch_size = -1
model.change_decoding_strategy(decoding_cfg)
computer = model.decoding.decoding.decoding_computer
model.encoder.set_default_att_context_size(att_context_size=[left, chunk, right])
prompt = torch.tensor([model.cfg.model_defaults.prompt_dictionary[lang]])

frame_samples = 1280
context_samples = ContextSize(left=left * frame_samples, chunk=chunk * frame_samples, right=right * frame_samples)

for wav in wavs:
    audio, sr = sf.read(wav, dtype="float32")
    assert sr == 16000 and audio.ndim == 1
    batch = torch.from_numpy(audio)[None]
    total = batch.shape[1]
    rest = torch.tensor([total])
    buffer = StreamingBatchedAudioBuffer(batch_size=1, context_samples=context_samples, dtype=batch.dtype, device="cpu")
    hyps, state = None, None
    decoded = []
    left_sample, right_sample = 0, min(context_samples.chunk + context_samples.right, total)
    steps = 0
    while left_sample < total:
        length = min(right_sample, total) - left_sample
        last_batch = length >= rest
        last = right_sample >= total
        lengths = torch.where(last_batch, rest, torch.full_like(rest, length))
        buffer.add_audio_batch_(batch[:, left_sample:right_sample], audio_lengths=lengths,
                                is_last_chunk=last, is_last_chunk_batch=last_batch)
        out, out_len = model(input_signal=buffer.samples, input_signal_length=buffer.context_size_batch.total(),
                             prompt_indices=prompt)
        out = out.transpose(1, 2)
        ctx = buffer.context_size.subsample(factor=frame_samples)
        ctx_batch = buffer.context_size_batch.subsample(factor=frame_samples)
        out = out[:, ctx.left:]
        to_decode = torch.where(last_batch, out_len - ctx_batch.left, ctx_batch.chunk)
        decoded.append(out[0, : int(to_decode[0])].clone())
        chunk_hyps, state = computer(x=out, out_len=to_decode, prev_batched_state=state)
        if hyps is None:
            hyps = chunk_hyps
        else:
            hyps.merge_(chunk_hyps)
        rest -= lengths
        left_sample = right_sample
        right_sample = min(right_sample + context_samples.chunk, total)
        steps += 1
    hyp = batched_hyps_to_hypotheses(hyps, batch_size=1)[0]
    tokens = [int(t) for t in hyp.y_sequence]
    frames = [int(t) for t in hyp.timestamp] if hyp.timestamp is not None else []
    text = model.tokenizer.ids_to_text(tokens)
    name = f"{Path(wav).stem}.{left}-{chunk}-{right}"
    save_file({"decoded": torch.cat(decoded).float().contiguous()}, out_dir / f"{name}.safetensors")
    meta = {"lang": lang, "left": left, "chunk": chunk, "right": right, "steps": steps,
            "tokens": tokens, "frames": frames, "text": text}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"{name} ({steps} steps): {text}", flush=True)
