"""
Stream audio from Azure Text-to-Speech using the en-US-AvaMultilingualNeural voice.
Processes audio chunks in real-time as they arrive.
"""

import azure.cognitiveservices.speech as speechsdk
import os
import pyaudio
import queue
import threading
import struct


def bytes_to_ms(num_bytes: int, sample_rate: int = 24000, bytes_per_sample: int = 2) -> float:
    """Convert bytes to milliseconds for PCM audio."""
    return (num_bytes / (sample_rate * bytes_per_sample)) * 1000


def is_silence(chunk: bytes, threshold: int = 500) -> bool:
    """
    Check if an audio chunk is silence based on amplitude threshold.

    Args:
        chunk: Raw PCM audio data (16-bit signed)
        threshold: Amplitude threshold below which audio is considered silence

    Returns:
        True if the chunk is silence, False otherwise
    """
    # Unpack 16-bit signed integers
    samples = struct.unpack(f'<{len(chunk)//2}h', chunk)
    # Check if max amplitude is below threshold
    max_amplitude = max(abs(s) for s in samples) if samples else 0
    return max_amplitude < threshold


def trim_leading_silence(chunk: bytes, threshold: int = 500) -> bytes:
    """
    Trim leading silence from an audio chunk.

    Args:
        chunk: Raw PCM audio data (16-bit signed)
        threshold: Amplitude threshold below which audio is considered silence

    Returns:
        Audio chunk with leading silence removed
    """
    samples = struct.unpack(f'<{len(chunk)//2}h', chunk)

    # Find first non-silent sample
    start_idx = 0
    for i, sample in enumerate(samples):
        if abs(sample) >= threshold:
            start_idx = i
            break
    else:
        # Entire chunk is silence
        return b''

    # Return from first non-silent sample onwards
    return struct.pack(f'<{len(samples) - start_idx}h', *samples[start_idx:])


def stream_azure_tts(text: str, subscription_key: str, region: str):
    """
    Stream audio from Azure TTS and play in real-time.

    Args:
        text: The text to synthesize
        subscription_key: Azure Speech subscription key
        region: Azure region (e.g., 'eastus')
    """
    # Create speech config
    speech_config = speechsdk.SpeechConfig(
        subscription=subscription_key,
        region=region
    )

    # Set the voice
    speech_config.speech_synthesis_voice_name = "en-US-AvaMultilingualNeural"

    # Set output format to raw PCM (no WAV header) for streaming
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
    )

    # No audio output config - we'll handle audio ourselves
    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=None
    )

    # Use a queue for thread-safe audio playback
    audio_queue = queue.Queue()
    playback_done = threading.Event()
    synthesis_done = threading.Event()
    found_audio = threading.Event()  # Track if we've found non-silent audio

    # Setup PyAudio for real-time playback in a separate thread
    def playback_thread():
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=24000,
            output=True
        )

        while True:
            try:
                chunk = audio_queue.get(timeout=0.1)
                if chunk is None:  # Sentinel to stop
                    break
                stream.write(chunk)
            except queue.Empty:
                if synthesis_done.is_set() and audio_queue.empty():
                    break

        stream.stop_stream()
        stream.close()
        p.terminate()
        playback_done.set()

    # Start playback thread
    player = threading.Thread(target=playback_thread)
    player.start()

    # Track chunk count
    chunk_count = [0]  # Use list to allow modification in nested function

    # Event handler for streaming chunks as they arrive
    def on_synthesizing(evt):
        if evt.result.audio_data:
            chunk = evt.result.audio_data
            chunk_size = len(chunk)
            chunk_count[0] += 1
            chunk_num = chunk_count[0]

            # Skip leading silence
            if not found_audio.is_set():
                if is_silence(chunk):
                    skipped_ms = bytes_to_ms(chunk_size)
                    print(f"Chunk {chunk_num}: {chunk_size} bytes / {skipped_ms:.0f}ms (all silence, skipped)")
                    return
                # First non-silent chunk - trim any leading silence
                trimmed_chunk = trim_leading_silence(chunk)
                if trimmed_chunk:
                    found_audio.set()
                    trimmed_bytes = chunk_size - len(trimmed_chunk)
                    trimmed_ms = bytes_to_ms(trimmed_bytes)
                    playing_ms = bytes_to_ms(len(trimmed_chunk))
                    print(f"Chunk {chunk_num}: {chunk_size} bytes (trimmed {trimmed_bytes} bytes / {trimmed_ms:.0f}ms of leading silence, playing {len(trimmed_chunk)} bytes / {playing_ms:.0f}ms)")
                    audio_queue.put(trimmed_chunk)
            else:
                chunk_ms = bytes_to_ms(chunk_size)
                print(f"Chunk {chunk_num}: {chunk_size} bytes / {chunk_ms:.0f}ms")
                audio_queue.put(chunk)

    def on_completed(evt):
        print("Synthesis completed event received.")
        synthesis_done.set()

    def on_canceled(evt):
        print(f"Synthesis canceled: {evt.result.cancellation_details.reason}")
        synthesis_done.set()

    # Connect event handlers
    synthesizer.synthesizing.connect(on_synthesizing)
    synthesizer.synthesis_completed.connect(on_completed)
    synthesizer.synthesis_canceled.connect(on_canceled)

    # Start synthesis
    print(f"Synthesizing: {text}")
    synthesizer.speak_text_async(text)

    # Wait for playback to complete
    playback_done.wait()
    player.join()
    print("Playback finished.")


def main():
    # Get credentials from environment variables
    subscription_key = os.environ.get("SUBSCRIPTION_SPEECH_KEY")
    region = os.environ.get("SUBSCRIPTION_SPEECH_REGION", "eastus")

    if not subscription_key:
        print("Please set SUBSCRIPTION_SPEECH_KEY environment variable")
        return

    # Example text to synthesize
    text = "Hello! This is a test of Azure Text-to-Speech streaming with the Ava Multilingual Neural voice. The audio is being streamed and played in real-time as chunks arrive from the server."

    stream_azure_tts(text, subscription_key, region)


if __name__ == "__main__":
    main()
