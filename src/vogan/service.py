"""Sentence plus voice sample to speech, with the checks a person's input needs."""

from pathlib import Path

from vogan.audio import AudioError, Waveform, load_audio, trim_silence
from vogan.ports import Converter, TextToSpeech

MIN_SAMPLE_SECONDS = 3.0
MAX_SAMPLE_SECONDS = 30.0
MAX_SENTENCE_CHARS = 300


class InputError(Exception):
    """A problem the user can fix; the message is shown to them."""


def prepare_reference(wave: Waveform) -> Waveform:
    trimmed = trim_silence(wave)
    if trimmed.duration < MIN_SAMPLE_SECONDS:
        raise InputError("Please record at least 3 seconds of speech.")
    keep = int(MAX_SAMPLE_SECONDS * trimmed.sample_rate)
    return Waveform(trimmed.samples[:keep], trimmed.sample_rate)


def validate_sentence(text: str, language: str) -> str:
    sentence = (text or "").strip()
    if not any(character.isalnum() for character in sentence):
        raise InputError("Please type a sentence to speak.")
    if len(sentence) > MAX_SENTENCE_CHARS:
        raise InputError(f"Please keep the sentence under {MAX_SENTENCE_CHARS} characters.")
    if language == "id" and any(character.isdigit() for character in sentence):
        raise InputError("The Indonesian voice skips digits. Please write numbers as words.")
    return sentence


class VoiceOverService:
    def __init__(self, tts: dict[str, TextToSpeech], converter: Converter) -> None:
        self.tts = tts
        self.converter = converter

    def speak(self, sentence: str, sample_path: Path | None, language: str) -> Waveform:
        if language not in self.tts:
            raise InputError(f"This demo does not offer the language '{language}'.")
        text = validate_sentence(sentence, language)
        if not sample_path:
            raise InputError("Please record or upload a voice sample.")
        try:
            sample = load_audio(Path(sample_path))
        except AudioError as error:
            raise InputError(str(error)) from error
        reference = prepare_reference(sample)
        return self.converter.convert(self.tts[language].synthesize(text), reference)
