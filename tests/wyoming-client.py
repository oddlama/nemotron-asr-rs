#!/usr/bin/env python3
"""A minimal Wyoming client, as Home Assistant drives a speech-to-text server:
describe, then transcribe a 16-bit PCM WAV file.

    wyoming-client.py HOST PORT FILE.wav LANGUAGE

prints the `info` event's first model and the transcript, as JSON.
"""
import json
import socket
import sys
import wave


def send(sock, kind, data=None, payload=b""):
    header = {"type": kind, "version": "1.5.4"}
    body = json.dumps(data).encode() if data else b""
    if body:
        header["data_length"] = len(body)
    if payload:
        header["payload_length"] = len(payload)
    sock.sendall(json.dumps(header).encode() + b"\n" + body + payload)


def receive(stream):
    header = json.loads(stream.readline())
    data = header.get("data") or {}
    if header.get("data_length"):
        data.update(json.loads(stream.read(header["data_length"])))
    if header.get("payload_length"):
        stream.read(header["payload_length"])
    return header["type"], data


host, port, path, language = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
with socket.create_connection((host, port)) as sock, sock.makefile("rb") as stream:
    send(sock, "describe")
    kind, info = receive(stream)
    assert kind == "info", kind
    model = info["asr"][0]["models"][0]
    with wave.open(path) as wav:
        audio = {"rate": wav.getframerate(), "width": wav.getsampwidth(), "channels": wav.getnchannels()}
        send(sock, "transcribe", {"language": language})
        send(sock, "audio-start", audio)
        while chunk := wav.readframes(1024):
            send(sock, "audio-chunk", audio, chunk)
    send(sock, "audio-stop")
    kind, transcript = receive(stream)
    assert kind == "transcript", kind
    print(json.dumps({"model": model["name"], "languages": model["languages"], "text": transcript["text"]}))
