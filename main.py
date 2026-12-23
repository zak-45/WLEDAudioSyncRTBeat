import logging
import math
import os
import queue
import signal
import statistics
import subprocess
import sys
import threading
import time
from collections import deque
from itertools import pairwise

import numpy as np
import requests
from dotenv import load_dotenv
from madmom.audio.signal import Signal
from madmom.features.beats import DBNBeatTrackingProcessor, RNNBeatProcessor
from madmom.processors import BufferProcessor

load_dotenv()
logging.basicConfig(level=os.environ.get('LOG_LEVEL', 'INFO').upper())
logging.getLogger('urllib3').setLevel(logging.WARNING)

URL = os.environ.get('URL', '').rstrip('/')
API_KEY = os.environ.get('API_KEY', '')
AUDIO_SINK = os.environ.get('AUDIO_SINK')
SILENCE_DB = float(os.environ.get('SILENCE_DB', '-50'))

RATE = 44100
FPS = 100
HOP = RATE // FPS
FRAME_SIZE = 2048
SILENCE_SECONDS = 3
REFRESH_SECONDS = 10
BPM_WINDOW = 6
BPM_TOLERANCE = 1.5
HTTP_TIMEOUT = 2

ENDPOINT = f'{URL}/api/beat-generator/real-time'
HEADERS = {'x-api-key': API_KEY}

outbox: queue.Queue[int | None] = queue.Queue(maxsize=1)
stopping = threading.Event()


def offer(message: int | None):
    try:
        outbox.get_nowait()
    except queue.Empty:
        pass
    outbox.put_nowait(message)


def send_loop():
    sent_bpm: int | None = None
    sent_at = 0.0
    failing = False

    while True:
        bpm = outbox.get()
        if bpm is None:
            method = 'DELETE' if sent_bpm is not None else None
        elif bpm != sent_bpm or time.monotonic() - sent_at >= REFRESH_SECONDS:
            method = 'POST'
        else:
            method = None

        if method:
            try:
                requests.request(method, ENDPOINT, json=None if bpm is None else {'bpm': bpm}, headers=HEADERS,
                                 timeout=HTTP_TIMEOUT).raise_for_status()
            except requests.RequestException as e:
                if not failing:
                    logging.warning('Request to core failed, retrying: %s', e)
                failing = True
            else:
                logging.debug('Core accepted %s', method if bpm is None else f'BPM {bpm}')
                sent_bpm, sent_at = bpm, time.monotonic()
                if failing:
                    logging.info('Core reachable again')
                failing = False

        if bpm is None and stopping.is_set():
            return


def detect(stream):
    rnn = RNNBeatProcessor(online=True, num_frames=1, origin='stream', fps=FPS)
    dbn = DBNBeatTrackingProcessor(online=True, fps=FPS)
    buffer = BufferProcessor(FRAME_SIZE)
    beats: deque[float] = deque(maxlen=BPM_WINDOW + 1)
    measured: int | None = None
    silent = True
    reset = True
    frame = 0
    silence_deadline = SILENCE_SECONDS

    while len(block := stream.read(HOP * 4)) == HOP * 4:
        samples = np.frombuffer(block, dtype=np.float32)
        level = 10 * math.log10(max(float(np.mean(np.square(samples))), 1e-10))
        frame += 1
        now = frame / FPS

        if level > SILENCE_DB:
            silent = False
            silence_deadline = now + SILENCE_SECONDS
        elif now >= silence_deadline:
            if not silent:
                logging.info('Silence')
            silent = True
            measured = None
            reset = True
            beats.clear()
            silence_deadline = now + SILENCE_SECONDS
            offer(None)

        activation = rnn(Signal(buffer(samples), sample_rate=RATE), reset=reset)
        found = dbn(activation, reset=reset)
        reset = False
        if silent or not len(found):
            continue

        beats.append(found[-1])
        if len(beats) < 3:
            continue
        logging.debug('Beat at %.1f BPM, %.1f dB', 60 / (beats[-1] - beats[-2]), level)
        intervals = [b - a for a, b in pairwise(beats)]
        typical = statistics.median_low(intervals)
        bpm = 60 / statistics.fmean(i for i in intervals if abs(i - typical) <= 0.1 * typical)
        if measured is None or abs(bpm - measured) >= BPM_TOLERANCE:
            measured = round(bpm)
            logging.info('BPM %d', measured)
        offer(measured)


def main():
    if URL and not API_KEY:
        sys.exit('API_KEY is required when URL is set')

    signal.signal(signal.SIGTERM, signal.default_int_handler)

    sender = None
    if URL:
        sender = threading.Thread(target=send_loop, daemon=True)
        sender.start()

    command = ['pw-record', '-P', '{ stream.capture.sink=true }',
               '--format', 'f32', '--rate', str(RATE), '--channels', '1']
    if AUDIO_SINK:
        command += ['--target', AUDIO_SINK]
    capture = subprocess.Popen(command + ['-'], stdout=subprocess.PIPE)
    logging.info('Listening to %s, %s', AUDIO_SINK or 'the default sink',
                 f'sending to {ENDPOINT}' if sender else 'not sending (URL is empty)')

    try:
        detect(capture.stdout)
        sys.exit(f'pw-record exited with code {capture.wait()}')
    except KeyboardInterrupt:
        logging.info('Stopping')
    finally:
        capture.terminate()
        if sender:
            stopping.set()
            offer(None)
            sender.join(HTTP_TIMEOUT * 2 + 1)


if __name__ == '__main__':
    main()
