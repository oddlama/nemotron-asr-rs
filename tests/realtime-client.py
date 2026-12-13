#!/usr/bin/env python3
"""An OpenAI Realtime transcription client (GA session shape): streams raw 24 kHz
16-bit mono PCM in 100 ms appends.

    realtime-client.py URL FILE.raw LANGUAGE MODE [DELAY [ITEMS]]

MODE `manual` turns turn detection off and commits at the end; `vad` uses server_vad
and appends 3 s of silence so the last turn ends by itself, and waits for ITEMS items
(default 1). Prints the event types in order,
each item's joined deltas and its completed transcript, as JSON.
"""
import asyncio
import base64
import json
import sys

import websockets


async def main():
    url, path, language, mode = sys.argv[1:5]
    delay = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
    items = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    with open(path, "rb") as f:
        audio = f.read()
    if mode == "vad":
        audio += bytes(24000 * 2 * 3)
    async with websockets.connect(url, subprotocols=["realtime"], max_size=None) as ws:
        created = json.loads(await ws.recv())
        assert created["type"] == "session.created", created
        transcription = {"model": "gpt-4o-transcribe", "language": language}
        if delay:
            transcription["delay"] = delay
        turn = None if mode == "manual" else {"type": "server_vad", "silence_duration_ms": 500}
        await ws.send(json.dumps({"type": "session.update", "session": {
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": transcription,
                "turn_detection": turn,
            }},
        }}))
        updated = json.loads(await ws.recv())
        assert updated["type"] == "session.updated", updated
        step = 4800
        for i in range(0, len(audio), step):
            chunk = base64.b64encode(audio[i:i + step]).decode()
            await ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": chunk}))
        if mode == "manual":
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        events, deltas, completed = [], {}, {}
        while len(completed) < items:
            event = json.loads(await asyncio.wait_for(ws.recv(), timeout=900))
            kind = event["type"]
            if kind == "error":
                raise SystemExit(f"error: {event['error']}")
            if not events or events[-1] != kind:
                events.append(kind)
            if kind == "conversation.item.input_audio_transcription.delta":
                deltas[event["item_id"]] = deltas.get(event["item_id"], "") + event["delta"]
            if kind == "conversation.item.input_audio_transcription.completed":
                completed[event["item_id"]] = {
                    "transcript": event["transcript"],
                    "seconds": event["usage"]["seconds"],
                }
    print(json.dumps({"events": events, "deltas": deltas, "completed": completed}, ensure_ascii=False))


asyncio.run(main())
