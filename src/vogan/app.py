"""The demo page."""

from collections.abc import Callable

import gradio as gr
import numpy as np

from vogan.service import InputError, VoiceOverService

NOTICE = "Only upload your own voice, or one you have permission to use."
LANGUAGE_NAMES = {"en": "English", "id": "Indonesian"}


def make_handler(service: VoiceOverService) -> Callable[[str | None, str, str], tuple[int, np.ndarray]]:
    def handle(sample: str | None, sentence: str, language: str) -> tuple[int, np.ndarray]:
        try:
            wave = service.speak(sentence, sample, language)
        except InputError as error:
            raise gr.Error(str(error)) from error
        return wave.sample_rate, wave.samples

    return handle


def build_app(service: VoiceOverService, languages: list[str]) -> gr.Blocks:
    with gr.Blocks(title="Voice-over GAN") as app:
        gr.Markdown(f"# Voice-over GAN\n{NOTICE}")
        sample = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your voice (5 to 10 seconds)")
        sentence = gr.Textbox(label="Sentence to speak", max_length=300)
        language = gr.Radio(
            [(LANGUAGE_NAMES[code], code) for code in languages], value=languages[0], label="Language"
        )
        button = gr.Button("Speak")
        output = gr.Audio(label="Result")
        button.click(make_handler(service), [sample, sentence, language], output)
    return app
