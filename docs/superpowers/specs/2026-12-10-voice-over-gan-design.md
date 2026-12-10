# Voice-over with GAN voice conversion: design

Date: 2026-12-10. Status: approved 2026-12-10.

Items marked **(proposed)** were chosen while writing this up and approved with the rest of the document.

## 1. Intent

A user uploads a short sample of their voice and types a sentence. A text-to-speech (TTS) model speaks the sentence in one fixed voice, and a GAN-trained model changes that speech into the user's voice.

This is a deep learning and speech recognition college project. Its main subject is **exploring GANs for voice alteration**. A finished general-purpose voice cloner is not needed.

```
typed sentence ──► TTS (one fixed voice) ──► content + pitch ──┐
                                                               ├─► GAN generator ──► mel ──► vocoder ──► audio
user's voice sample (a few seconds) ──► speaker encoder ───────┘
```

## 2. Goals, non-goals, anti-goals

**Goals**
- Zero-shot: a new user's voice works from a few seconds of audio, with no per-user training.
- Test the hypothesis that training for one fixed input voice improves conversion.
- Measure what the GAN itself contributes.
- A demo: upload or record a sample, type a sentence, hear the result.
- English first, then Indonesian.

**Non-goals**
- Converting arbitrary people's recordings (any-to-any).
- Training our own TTS, speaker encoder or vocoder.
- Per-user fine-tuning.
- Copying the user's rhythm or accent. Timing comes from the TTS voice.
- Beating kNN-VC. It is a reference point only.

**Anti-goals** (failure even if it runs)
- The GAN is only a vocoder or add-on and does not do the voice change.
- A score that the model was trained to maximise is reported as evidence of likeness.
- Only the best examples are reported.

## 3. Constraints

- Training runs on Google Colab with a T4 GPU, about 113 GB of local disk.
- The data is LibriTTS `train-clean-100`, from the Hugging Face dataset `DiggerBicker/voice-clone`.
- The existing code is in the team's shared Drive folder, `vc_project`. It is not modified.
- Existing checkpoints are in `MyDrive/vc_fix_run/` (`stage1/best.pt`, `stage2/best.pt`).
- Only use voices of people who agreed to have their voice converted.
- The deadline and grading rubric are not known.

## 4. Where we are now

The current system takes HuBERT layer 9 content features, a normalised pitch contour and a speaker embedding, and produces a mel spectrogram. A gated AdaIN generator is trained against a four-band discriminator (relativistic least-squares GAN). A pretrained HiFi-GAN produces the audio.

On 15 unseen-speaker pairs, scored by an independent speaker verifier (WavLM-SV):

| System | Similarity to target | Similarity to source |
|---|---|---|
| Current model | 0.78 | 0.76 |
| kNN-VC | 0.90 | 0.56 |

Likely causes, not yet proven:
- The speaker encoder is weak (same speaker 0.62, different speakers 0.40).
- Stage 2 trains against that same encoder. Its score (0.98) is higher than a real person scores against themselves, which suggests the generator learned to fool it.
- Pitch features at inference disagree with the cached training features (voiced/unvoiced agreement 0.71 to 0.78).

The current runs used many source speakers, so the single-voice hypothesis is untested.

The last notebook run was about 9,800 and 4,900 steps, not the 20,000 and 10,000 its text states, because an epoch has only 244 batches.

## 5. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Swap in a stronger speaker encoder, retrain, feed TTS audio at inference | Least work. Does not test the hypothesis |
| **B** | A, plus training on matched pairs: TTS and a real speaker saying the same sentence | Tests the hypothesis and gives conversion a real target. Needs time alignment |
| C | Fine-tune a ready-made GAN converter (FreeVC) | Probably sounds best. Little of our own GAN to explore |

**Chosen: B.** It serves both the hypothesis and the GAN focus.

## 6. The experiment: four steps, then Indonesian

All four are scored on the same test set (section 8), with TTS audio as input.

| Step | Model | Answers |
|---|---|---|
| 1 | Current `stage2/best.pt`, unchanged | Starting point |
| 2 | New speaker encoder and content features, real speakers only | How much do better parts give? |
| 3 | Step 2 plus matched pairs | Does the single-voice hypothesis hold? (2 vs 3) |
| 4 | Step 3 with the GAN turned off | What does the GAN contribute? (3 vs 4) |
| 5 | Chosen model with an Indonesian TTS voice | Does it carry over to another language? |

Step 1 runs with the two fixes the last notebook applied to `infer.py` (pitch scale) and `metrics.py` (distortion formula).

Steps 2, 3 and 4 use the same number of training steps (30,000 **(proposed)**), batch size (32), seed and data split, so that 2 vs 3 and 3 vs 4 each change one thing. The data split is the train, validation and test speaker lists in the current `splits.json`. Mel normalisation (`mel_stats.pt`) and all other settings stay as in `train_vc.py`.

**(proposed)** Each of steps 2, 3 and 4 is scored using its final checkpoint, not a "best" one picked by a metric.

## 7. Model and training

### Parts

| Part | Choice |
|---|---|
| English TTS **(proposed)** | Kokoro-82M, one fixed voice. The builder picks the voice before any data is made, and it never changes |
| Indonesian TTS | `facebook/mms-tts-ind` (non-commercial licence), fixed seed |
| Content features | XLS-R (`facebook/wav2vec2-xls-r-300m`). HuBERT layer 9 is also tried in step 2 |
| Speaker encoder | ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`), frozen, 192 numbers per voice |
| Generator | The current `VCGenerator`, with input sizes changed to match |
| Discriminator | The current `MultiBandDiscriminator` |
| Vocoder | The current pretrained HiFi-GAN (22.05 kHz), frozen |

**Choosing the content features.** Train step 2 once with each, compare likeness and word error rate (section 8) on the **validation** speakers, and use the better one for steps 3 and 4. Keep XLS-R unless HuBERT is clearly better. If HuBERT wins, step 5 first needs an XLS-R model trained the same way.

### One feature path

Training and inference call the same code to extract content, pitch, mel and speaker embedding. The feature cache is rebuilt from audio with that code. The old cache is not reused.

### Training data

**Self-reconstruction** (steps 2, 3, 4): a real recording of speaker B is rebuilt from its own content and pitch plus B's speaker embedding.

**Matched pairs** (steps 3, 4):
1. Take the transcript of a real recording of speaker B (training speakers only).
2. Synthesise it with the fixed TTS voice.
3. Extract content features from both and align them with dynamic time warping.
4. Warp the TTS content features onto the real recording's timeline.
5. The model gets the warped TTS content, B's embedding and a pitch contour, and must produce B's real mel.

Rules:
- The speaker embedding comes from a **different** recording of B, in both paths. This stops the embedding from carrying the answer.
- **(proposed)** The pitch contour in step 5 comes from the real recording, normalised as now. The model learns to follow whatever contour it is given, and at inference it follows the TTS contour. Using the TTS contour in training would ask it to guess B's intonation, which tends to blur the output.
- Pairs that align badly are dropped. Report how many.
- **(proposed)** Each batch is half self-reconstruction, half matched pairs.

### Losses

- Keep the current reconstruction losses (weighted mel, cepstral, delta, band statistics, voicing) and the GAN losses (adversarial and feature matching), on both paths.
- **(proposed)** Remove the Stage 2 speaker-similarity, margin and energy-contour losses. Matched pairs give conversion a real target, and removing them keeps the speaker scores honest.
- **GAN off (step 4):** adversarial and feature-matching weights are zero and the discriminator is not trained. Nothing else changes.

## 8. Evaluation

**Test set (proposed).** The 13 test speakers listed in the current `splits.json`, never used in training. 10 fixed sentences that appear in no training transcript, so 130 outputs per step. One reference clip of 5 to 10 seconds per speaker feeds the model. A **different** clip of the same speaker is used for scoring.

| Measure | How |
|---|---|
| Likeness | WavLM-SV similarity to the target and to the TTS voice, and the share of outputs closer to the target |
| Intelligibility | Whisper word error rate against the typed sentence |
| Human listening | At least 5 listeners rate likeness and naturalness from 1 to 5, without knowing which step made the clip |
| Reference points | kNN-VC on the same pairs, unchanged TTS audio, and real recording against real recording of one speaker |

- WavLM-SV is never used in training.
- Report all outputs, with mean and 95% confidence interval.
- A difference between two steps counts only if the interval of the paired differences excludes zero.

**Success.** The project succeeds when steps 1 to 4 are run and reported honestly, whichever way the hypothesis comes out. **(proposed)** The demo is good enough when at least 80% of outputs are closer to the target than to the TTS voice, and words stay understandable (error rate within 10 points of the raw TTS).

## 9. Indonesian (step 5)

1. Run `mms-tts-ind` audio through the English-trained model and listen. No new data.
2. Score it with the same measures, using 10 Indonesian sentences.
3. Only if it is not good enough: add Indonesian speakers (Common Voice or TITML-IDN) and train further.

Indonesian results are reported separately from English.

## 10. Demo

**(proposed)** A Gradio page run from the Colab notebook: record or upload a sample, type a sentence, choose the language (Indonesian appears after step 5), play the result. It states that users may only upload their own voice or one they have permission for.

## 11. Left to the builder

- How the code is arranged (clean architecture, type hints, tests) and how it gets into Colab.
- The XLS-R layer, chosen on validation speakers.
- Alignment settings and the threshold for dropping pairs.
- The Kokoro voice.
- Feature caching format and storage.

Check before building: that the dataset archive includes transcripts for each recording. If it does not, get them from the official LibriTTS release.

## 12. Risks

| Risk | What to do |
|---|---|
| Alignment is poor and output is blurry | Inspect aligned pairs before training. Tighten the drop threshold |
| 8,000 or so training recordings are too few | Add LibriTTS `train-clean-360` if disk and time allow |
| Matched pairs do not help | That is a valid result. Report it |
| Colab disconnects during a 3 hour run | Save checkpoints to Drive and resume, including optimiser state |
| ECAPA, trained mostly on English, describes Indonesian speakers poorly | Measured in step 5 |
