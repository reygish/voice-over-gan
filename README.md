# Voice-over GAN

Type a sentence, a TTS model speaks it, and a GAN-trained model changes it into the voice from a short sample. A deep learning and speech recognition college project exploring GANs for voice alteration.

Only use voices of people who agreed to have their voice converted.

- [Design](docs/superpowers/specs/2026-12-10-voice-over-gan-design.md)
- [Implementation plan](docs/superpowers/plans/2026-12-10-voice-over-gan.md)

## Run it (Google Colab, T4 GPU)

Open `notebooks/run_colab.ipynb` in Colab and run from the top. First copy `mel_speaker_encoder.pt` from the team's `vc_project/checkpoints` into `MyDrive/vc_fix_run/`.

| Order | What happens | Rough time |
|---|---|---|
| Check | Every model loads and runs once | minutes |
| Data | LibriTTS download, pick the XLS-R layer | under an hour (estimate) |
| Step 1, TTS, kNN-VC | Starting point and reference points | minutes each (estimate) |
| Step 2 | Two trainings: XLS-R and HuBERT | about 3 hours each |
| Steps 3 and 4 | Matched pairs, then two trainings | about 3 hours each |
| Results | Scores, comparisons, listening test | under an hour (estimate) |

Training times assume about 2.9 steps per second, the speed of the team's last run. Four trainings will not fit in one free Colab session. After a disconnect, run from the top: finished trainings and scores are skipped, an unfinished training resumes from its last saved step, and the data and features it still needs are rebuilt (too big for Drive). Building features and matched pairs may itself take hours; this has not been timed yet.

Results are in `MyDrive/vogan_run/eval/`. A difference counts only when `compare` says "clear difference".

## Work on the code

Use the `speech_recognition` conda environment.

```bash
conda run -n speech_recognition pip install -e ".[dev,demo]"
```

All commands: `python -m vogan.cli --help`, run from the repository root.

## Credits and licences

- `src/vogan/vendor/` and `reference/team/` come from the team's earlier voice conversion project.
- The Indonesian voice `facebook/mms-tts-ind` is licensed for non-commercial use only.
