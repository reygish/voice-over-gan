# Voice-over GAN Implementation Plan

> The tests this plan describes were used during the build, then removed to keep the project simple.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Type a sentence, have one fixed TTS voice speak it, convert it with a GAN-trained model into the voice from a short sample, and measure the four-step experiment.

**Architecture:** A `vogan` package. Pure logic (audio, alignment, statistics) depends only on numpy, torch and librosa; every pretrained model sits behind a small protocol so tests use fakes. Code is written and tested on the Mac; the real data, training and scoring run in one Colab notebook.

**Tech Stack:** Python 3.10+, PyTorch, librosa, transformers (XLS-R, HuBERT, MMS-TTS, WavLM-SV, Whisper), speechbrain (ECAPA-TDNN), kokoro-onnx, gradio, jiwer, pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-voice-over-gan-design.md`

## Global Constraints

- Local Python is the conda env `speech_recognition` (3.10). Every command is `conda run -n speech_recognition ...`. Never use or install into the global Python.
- Code must run on Python 3.10 (local) and 3.13 (Colab). Use `kokoro-onnx`; the `kokoro` package does not support 3.13.
- Type hints on all functions. Import names directly (`from x import y`). Small files with one job.
- Work on branch `feat/pipeline`. Commit after every task. No co-author or tool attribution in commits.
- Never commit audio, checkpoints, caches or tokens (`.gitignore` already covers them).
- Audio grid: 22050 Hz, `n_fft=1024`, `hop=256`, 80 mel bins, 0 to 8000 Hz. Models that need 16 kHz get a resampled copy.
- One feature path: training, evaluation and demo call the same extraction functions.
- Training: batch 32, 30,000 steps, seed 42, segment 172 frames, final checkpoint only.
- WavLM-SV is used for scoring only, never in training.
- Unit tests download no models. Tests that need real models are marked `slow` and run in Colab.

## Review Focus

1. A sample that is too short, silent or very long: shorter than 3 s of speech or silent is refused with a message; longer than 30 s is cut to 30 s. (Task 6)
2. Phone uploads (stereo, 48 kHz, m4a/mp3, broken file): converted to mono and resampled, or refused with a readable message. (Task 2)
3. An empty or very long sentence, or digits in Indonesian (MMS-TTS drops them silently): refused with a message. (Task 6)
4. Colab disconnects while caching or training: half-written files are never treated as finished, and training resumes at the saved step. (Tasks 3 and 5)
5. A test speaker with no 5 to 10 s clip: the two longest different clips are used instead of crashing. (Task 7)

## File Structure

```
pyproject.toml
reference/team/          team's original files, read-only, never imported
configs/                 splits.json, mel_stats.json, sentences_en.txt, sentences_id.txt
src/vogan/
  vendor/                models.py, vocoder.py (team's, unchanged)
  audio.py               Waveform, loading, trimming
  features.py            mel, pitch, FrameFeatures
  ports.py               protocols for every model
  adapters/              content.py, speaker.py, tts.py, vocoding.py, scoring.py
  cache.py               feature cache on disk
  alignment.py           time warping and matched pairs
  dataset.py             training items
  losses.py              losses ported from the team's trainer
  train.py               TrainConfig and training loop
  converters.py          GAN, legacy, identity, kNN-VC
  service.py             sentence + sample -> audio, with input checks
  evaluation.py          trials, scoring, statistics
  listening.py           blinded listening test
  corpus.py              download and locate LibriTTS
  app.py                 gradio page
  cli.py                 one command per stage
notebooks/run_colab.ipynb
tests/
```

---

### Task 1: Project skeleton and team code

**Files:**
- Create: `pyproject.toml`, `src/vogan/__init__.py`, `src/vogan/vendor/{__init__,models,vocoder}.py`, `reference/team/{train_vc,data,infer,metrics,evaluate_and_render}.py`, `configs/splits.json`, `configs/mel_stats.json`, `configs/sentences_en.txt`, `configs/sentences_id.txt`, `scripts/import_team_configs.py`
- Test: `tests/test_skeleton.py`

**Interfaces:**
- Produces: `vogan.vendor.models.{VCGenerator, MultiBandDiscriminator, MelSpeakerEncoder}`, `vogan.vendor.vocoder.load_hifigan_vocoder`; `configs/splits.json` = `{"train": [...], "val": [...], "test": [...]}` with entries `"<speaker>/<chapter>/<utterance>"`; `configs/mel_stats.json` = `{"mean": [80 floats], "std": [80 floats]}`.

- [ ] **Step 1:** Create branch `feat/pipeline`.
- [ ] **Step 2:** With the user's OK, download from the team's shared Drive folder `vc_project` using exact-bytes download, not the text reader (it loses indentation): `models.py`, `vocoder.py`, `train_vc.py`, `data.py`, `infer.py`, `metrics.py`, `evaluate_and_render.py`, `splits.json`, `mel_stats.pt`. Keep the downloads in the scratchpad; copy `models.py` and `vocoder.py` to `src/vogan/vendor/`, the five scripts to `reference/team/`.
- [ ] **Step 3:** Write `pyproject.toml`: package `vogan` under `src/`, `requires-python = ">=3.10"`, dependencies `torch torchaudio numpy librosa soundfile scipy transformers huggingface_hub speechbrain kokoro-onnx jiwer`; extras `demo = ["gradio"]`, `dev = ["pytest", "ruff"]`; pytest marker `slow`, default `-m "not slow"`.
- [ ] **Step 4:** Install: `conda run -n speech_recognition pip install -e ".[dev,demo]"`. Expected: ends with `Successfully installed ... vogan`.
- [ ] **Step 5: Write the failing test**

```python
def test_splits_are_speaker_disjoint():
    s = json.loads(Path("configs/splits.json").read_text())
    spk = {k: {u.split("/")[0] for u in s[k]} for k in ("train", "val", "test")}
    assert len(spk["val"]) == 13 and len(spk["test"]) == 13
    assert not (spk["train"] & spk["val"] or spk["train"] & spk["test"] or spk["val"] & spk["test"])

def test_mel_stats_have_80_bins():
    stats = json.loads(Path("configs/mel_stats.json").read_text())
    assert len(stats["mean"]) == len(stats["std"]) == 80 and min(stats["std"]) > 0

def test_generator_accepts_new_input_sizes():
    gen = VCGenerator(content_dim=1024, speaker_dim=192, hidden_dim=192)
    mel, vuv = gen(torch.randn(2, 64, 1024), torch.randn(2, 192), torch.randn(2, 64, 2))
    assert mel.shape == (2, 80, 64) and vuv.shape == (2, 1, 64)
```

- [ ] **Step 6:** Run `conda run -n speech_recognition pytest tests/test_skeleton.py -v`. Expected: the two config tests FAIL (files missing).
- [ ] **Step 7:** Write `scripts/import_team_configs.py` with `main(source_dir: Path, out_dir: Path) -> None`. It reads `splits.json` keys `train_files`, `val_files`, `test_files` (cache paths ending `<spk>/<chap>/<utt>.npz`) and `mel_stats.pt` (`torch.load(..., weights_only=True)`, keys `mel_mean`, `mel_std`). Run it on the scratchpad downloads.
- [ ] **Step 8:** Write the sentence files, one per line.

`configs/sentences_en.txt`:
```
The meeting has moved to Thursday afternoon.
Could you send me the report before lunch?
A small red boat drifted slowly across the lake.
Please remember to lock the door when you leave.
Our train arrives at the central station in ten minutes.
She laughed and said the puzzle was far too easy.
Heavy rain is expected along the northern coast tonight.
This recording was made to test a student project.
He keeps three old cameras on the top shelf.
Thank you for listening, and have a wonderful day.
```

`configs/sentences_id.txt`:
```
Rapat dipindahkan ke hari Kamis sore.
Tolong kirim laporannya sebelum makan siang.
Sebuah perahu merah kecil melintasi danau dengan pelan.
Jangan lupa mengunci pintu saat kamu pergi.
Kereta kami tiba di stasiun pusat sepuluh menit lagi.
Dia tertawa dan bilang teka-tekinya terlalu mudah.
Hujan lebat diperkirakan turun di pantai utara malam ini.
Rekaman ini dibuat untuk menguji proyek mahasiswa.
Dia menyimpan tiga kamera tua di rak paling atas.
Terima kasih sudah mendengarkan, semoga harimu menyenangkan.
```

- [ ] **Step 9:** Run the tests. Expected: 3 PASS. Commit `chore: add package skeleton, team model code and configs`.

---

### Task 2: Audio and frame features

**Files:**
- Create: `src/vogan/audio.py`, `src/vogan/features.py`
- Test: `tests/test_audio.py`, `tests/test_features.py`

**Interfaces:**
- Produces:
  - `Waveform(samples: np.ndarray, sample_rate: int)` (frozen, mono float32) with `resample(sample_rate: int) -> Waveform`, `duration: float`
  - `load_audio(path: Path) -> Waveform`; raises `AudioError(str)`
  - `trim_silence(wave: Waveform, top_db: float = 40.0) -> Waveform` (empty result for silence)
  - `compute_mel(wave: Waveform) -> np.ndarray` `[80, T]`, parameters as `compute_mel_22k` in `reference/team/infer.py`
  - `extract_pitch(wave: Waveform, n_frames: int) -> np.ndarray` `[n_frames, 2]`, normalised
  - `normalize_f0_contour(f0: np.ndarray) -> np.ndarray`, copied from `reference/team/data.py`
  - `MelNormalizer(stats_path: Path = Path("configs/mel_stats.json"))` with `normalize(mel: torch.Tensor) -> torch.Tensor`, `denormalize(...)` for `[..., 80, T]`

- [ ] **Step 1: Write the failing tests** (`tone(seconds, sr)` is a 200 Hz sine helper)

```python
def test_load_downmixes_stereo(tmp_path):
    sf.write(tmp_path / "s.wav", np.stack([tone(1, 48000)] * 2, axis=1), 48000)
    wave = load_audio(tmp_path / "s.wav")
    assert wave.samples.ndim == 1 and wave.sample_rate == 48000
    assert wave.resample(16000).samples.shape[0] == 16000

def test_load_broken_file_raises_readable_error(tmp_path):
    (tmp_path / "x.m4a").write_bytes(b"not audio")
    with pytest.raises(AudioError, match="could not be read"):
        load_audio(tmp_path / "x.m4a")

def test_trim_silence_of_silence_is_empty():
    assert trim_silence(Waveform(np.zeros(22050, np.float32), 22050)).duration == 0

def test_mel_and_pitch_share_the_frame_grid():
    wave = Waveform(tone(1, 22050), 22050)
    mel = compute_mel(wave)
    f0 = extract_pitch(wave, mel.shape[1])
    assert mel.shape[0] == 80 and f0.shape == (mel.shape[1], 2)
    assert set(np.unique(f0[:, 1])) <= {0.0, 1.0} and np.abs(f0[:, 0]).max() <= 3.0

def test_normalizer_round_trip():
    n = MelNormalizer()
    mel = torch.randn(1, 80, 10)
    assert torch.allclose(n.denormalize(n.normalize(mel)), mel, atol=1e-5)
```

- [ ] **Step 2:** Run `conda run -n speech_recognition pytest tests/test_audio.py tests/test_features.py -v`. Expected: FAIL (import errors).
- [ ] **Step 3:** Implement. `load_audio` tries `soundfile`, then `librosa.load(path, sr=None, mono=True)` for m4a/mp3, and wraps any failure in `AudioError("<name> could not be read as audio")`. m4a needs ffmpeg; the Colab notebook has it.
- [ ] **Step 4:** Run the tests. Expected: PASS. Commit `feat: audio loading and frame features`.

---

### Task 3: Model adapters and feature cache

**Files:**
- Create: `src/vogan/ports.py`, `src/vogan/adapters/{__init__,content,speaker,tts,vocoding}.py`, `src/vogan/cache.py`, `tests/fakes.py`
- Test: `tests/test_cache.py`, `tests/test_adapters_slow.py`

**Interfaces:**
- Consumes: Task 2.
- Produces:
  - `ports.py` protocols: `TextToSpeech.synthesize(text: str) -> Waveform`; `ContentExtractor` with `spec: str`, `dim: int`, `extract(wave: Waveform, n_frames: int) -> np.ndarray` `[n_frames, dim]`; `SpeakerEncoder` with `dim: int`, `embed(wave: Waveform) -> np.ndarray` (L2-normalised); `Vocoder.render(mel: np.ndarray) -> Waveform`
  - `make_content_extractor(spec: str, device: str) -> ContentExtractor`; spec is `"xlsr:<layer>"` or `"hubert:9"`; hidden states interpolated linearly to `n_frames` as in `extract_hubert_l9`; the model is loaded once per extractor
  - `EcapaEncoder(device)` (dim 192, 16 kHz input)
  - `KokoroTts(model_dir: Path, voice: str = "af_heart")` (downloads `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the kokoro-onnx GitHub release `model-files-v1.0`; `lang="en-us"`, `speed=1.0`); `MmsTts(device, seed: int = 42)` for `facebook/mms-tts-ind`, seeding before every call
  - `HifiGanVocoder(device)` wrapping `load_hifigan_vocoder`
  - `FrameFeatures(content, f0, mel)`; `extract_features(wave: Waveform, content: ContentExtractor) -> FrameFeatures` in `cache.py` (trims silence, resamples to 22050, mel sets the frame count)
  - `cache_dir(root: Path, spec: str) -> Path` (`root / spec.replace(":", "-")`); `cache_path(root, spec, utt_id) -> Path`
  - `write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None`
  - `build_cache(utt_ids: list[str], corpus_root: Path, root: Path, content, speaker) -> int` (returns number newly written; npz keys `content` float16, `f0` float32, `mel` float32, `speaker` float32; skips existing files)
- `tests/fakes.py`: `FakeContent(dim=8)`, `FakeSpeaker(dim=4)`, `FakeTts`, `FakeVocoder`, all deterministic from the input; `FakeContent.spec` defaults to `"fake:0"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_build_cache_writes_and_then_skips(tmp_path, corpus):   # corpus: fixture with 2 speakers x 2 tone wavs
    args = (corpus.utt_ids, corpus.root, tmp_path, FakeContent(), FakeSpeaker())
    assert build_cache(*args) == 4
    assert build_cache(*args) == 0
    d = np.load(cache_path(tmp_path, "fake:0", corpus.utt_ids[0]))
    assert d["content"].shape[0] == d["mel"].shape[1] == d["f0"].shape[0]

def test_interrupted_write_leaves_no_finished_file(tmp_path, monkeypatch):
    def boom(*a, **k): raise KeyboardInterrupt
    monkeypatch.setattr(np, "savez", boom)
    with pytest.raises(KeyboardInterrupt):
        write_npz_atomic(tmp_path / "a.npz", {"x": np.zeros(3)})
    assert not (tmp_path / "a.npz").exists()
```

and in `test_adapters_slow.py`, marked `slow`: each real extractor returns `[n_frames, dim]` (XLS-R dim 1024, HuBERT 768), ECAPA returns a 192-vector of norm 1, and both TTS adapters return more than 1 s of audio for the first sentence of their file.

- [ ] **Step 2:** Run `conda run -n speech_recognition pytest tests/test_cache.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. `write_npz_atomic` writes to `<path>.tmp.npz` then `os.replace`. Utterance wav is `corpus_root/<utt_id>.wav`.
- [ ] **Step 4:** Run the tests. Expected: PASS. Commit `feat: model adapters and feature cache`.

---

### Task 4: Matched pairs and training items

**Files:**
- Create: `src/vogan/alignment.py`, `src/vogan/dataset.py`
- Test: `tests/test_alignment.py`, `tests/test_dataset.py`

**Interfaces:**
- Consumes: Task 3 cache layout and ports.
- Produces:
  - `dtw_align(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]`: frame index path `[L, 2]` (source, target), ascending, and mean cosine cost
  - `warp_to_target(source: np.ndarray, path: np.ndarray, target_len: int) -> np.ndarray` `[target_len, C]`, averaging source frames matched to each target frame
  - `build_pairs(utt_ids, corpus_root, root, tts: TextToSpeech, content, max_ratio: float = 1.5, drop_quantile: float = 0.95) -> PairReport(total: int, kept: int)`: adds `tts_content` (float16, already warped), `align_cost`, `pair_ok` to each npz; transcript is `<utt>.normalized.txt`; resumable
  - `VcDataset(utt_ids, root, spec, normalizer, segment_frames: int = 172, pair_fraction: float, seed: int)`; items hold `content`, `f0`, `mel_raw`, `mel_norm`, `speaker`, `used_pair: bool`

Rules for `VcDataset`: `speaker` comes from a different utterance of the same speaker (the only utterance if there is no other). `content` is `tts_content` when `pair_ok` and the item's draw is below `pair_fraction`, else the real `content`. `f0` and `mel` are always from the real recording. The crop and the speaker draw use a generator separate from the pair draw, so runs with different `pair_fraction` see the same crops. Short items are edge-padded.

`build_pairs` drops a pair when the TTS/real duration ratio is above `max_ratio` or below `1/max_ratio`, or its cost is above the `drop_quantile` of all costs.

- [ ] **Step 1: Write the failing tests**

```python
def test_warp_recovers_a_time_stretched_signal():
    target = np.eye(6, dtype=np.float32)
    source = np.repeat(target, 2, axis=0)            # same content, half the speed
    path, cost = dtw_align(source, target)
    assert cost < 1e-6
    assert np.allclose(warp_to_target(source, path, len(target)), target)

def test_build_pairs_drops_bad_duration_ratio(cache):   # one TTS output 3x too long
    report = build_pairs(...)
    assert report.kept == report.total - 1

def test_pair_items_change_only_the_content(cache):
    a = VcDataset(..., pair_fraction=0.0, seed=42)[0]
    b = VcDataset(..., pair_fraction=1.0, seed=42)[0]
    assert b["used_pair"] and not a["used_pair"]
    assert torch.equal(a["mel_raw"], b["mel_raw"]) and torch.equal(a["f0"], b["f0"])
    assert torch.equal(a["speaker"], b["speaker"]) and not torch.equal(a["content"], b["content"])

def test_speaker_comes_from_another_recording(cache):
    item = VcDataset(..., pair_fraction=0.0, seed=42)[0]
    own = torch.from_numpy(np.load(cache.first_path)["speaker"])
    assert not torch.equal(item["speaker"], own)
```

(`cache` is a fixture that runs `build_cache` with the fakes on a tiny corpus with transcripts; `...` stands for its paths.)

- [ ] **Step 2:** Run the two test files. Expected: FAIL.
- [ ] **Step 3:** Implement. Use `librosa.sequence.dtw(X=source.T, Y=target.T, metric="cosine")`; the path comes back reversed. Cost is the mean cosine distance along the path. `pair_fraction` of 0.5 over a shuffled set gives the half-and-half batches of the spec on average.
- [ ] **Step 4:** Run the tests. Expected: PASS. Commit `feat: matched pairs and training dataset`.

---

### Task 5: Training

**Files:**
- Create: `src/vogan/losses.py`, `src/vogan/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `VcDataset`, `MelNormalizer`, vendored models.
- Produces:
  - `losses.py`: `ralsgan_d_loss`, `ralsgan_g_loss`, `feature_matching_loss`, `weighted_mel_l1`, `delta_mel_loss`, `band_stats_loss`, `cepstral_l1_loss`, ported unchanged from `reference/team/train_vc.py` and `metrics.py`
  - `TrainConfig(content: str, pair_fraction: float, use_gan: bool, steps: int = 30000, batch_size: int = 32, seed: int = 42, segment_frames: int = 172, hidden_dim: int = 192, disc_ch: int = 64, save_every: int = 1000)`
  - `preset(step: Literal["step2", "step3", "step4"], content: str) -> TrainConfig`
  - `train(config, utt_ids: list[str], cache_root: Path, out_dir: Path, device: str) -> Path` (returns `out_dir/final.pt`; resumes from `out_dir/latest.pt`)
  - Checkpoint keys: `gen`, `disc`, `opt_g`, `opt_d`, `sched_g`, `sched_d`, `step`, `config` (plain dict), loadable with `weights_only=True`

Fixed values (from the team's trainer): weights mel 10, cepstral 5, delta 2, band 1, voicing 0.5, adversarial 0.125, feature matching 2; AdamW, `lr_g=4e-4`, `lr_d=2e-4`, `betas=(0.8, 0.99)`; cosine decay to `2e-5` over `steps`; discriminator input noise 0.05; gradient clip 5.0. No speaker-similarity, margin or contour loss. The data loader is shuffled by its own `torch.Generator` seeded with `seed`.

- [ ] **Step 1: Write the failing tests** (tiny config: `steps=4, batch_size=2, segment_frames=32, hidden_dim=16, disc_ch=8, save_every=2`)

```python
def test_presets_differ_in_one_thing_each():
    s2, s3, s4 = (preset(n, "xlsr:12") for n in ("step2", "step3", "step4"))
    assert (s2.pair_fraction, s2.use_gan, s2.steps) == (0.0, True, 30000)
    assert s3 == replace(s2, pair_fraction=0.5)
    assert s4 == replace(s3, use_gan=False)

def test_gan_off_leaves_discriminator_untouched(cache, tmp_path):
    ckpt = torch.load(train(tiny(use_gan=False), ..., tmp_path, "cpu"), weights_only=True)
    torch.manual_seed(42)
    VCGenerator(content_dim=8, speaker_dim=4, hidden_dim=16)
    fresh = MultiBandDiscriminator(base_ch=8).state_dict()
    assert all(torch.equal(ckpt["disc"][k], v) for k, v in fresh.items())

def test_resume_continues_from_saved_step(cache, tmp_path):
    train(tiny(steps=2), ..., tmp_path, "cpu")
    (tmp_path / "final.pt").unlink()
    ckpt = torch.load(train(tiny(steps=4), ..., tmp_path, "cpu"), weights_only=True)
    assert ckpt["step"] == 4
```

- [ ] **Step 2:** Run `conda run -n speech_recognition pytest tests/test_train.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Seed before building the generator, then the discriminator. Content and speaker sizes come from the first dataset item. Save `latest.pt` atomically every `save_every` steps. Log losses and the discriminator margin every 100 steps to stdout and `out_dir/history.jsonl`.
- [ ] **Step 4:** Run the tests. Expected: PASS. Commit `feat: GAN training with resume`.

---

### Task 6: Converters and the voice-over service

**Files:**
- Create: `src/vogan/converters.py`, `src/vogan/service.py`
- Test: `tests/test_converters.py`, `tests/test_service.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 5.
- Produces:
  - protocol `Converter.convert(source: Waveform, reference: Waveform) -> Waveform` (in `ports.py`)
  - `GanConverter(checkpoint: Path, content: ContentExtractor, speaker: SpeakerEncoder, vocoder: Vocoder, device: str)`; raises `ValueError` if `content.spec` differs from the checkpoint's
  - `LegacyConverter(checkpoint: Path, speaker_ckpt: Path, vocoder, device)`: step 1. HuBERT layer 9, `extract_pitch` (which carries the pitch-scale fix), `MelSpeakerEncoder` on the normalised reference mel, `hidden_dim` from the checkpoint's `model_cfg`
  - `IdentityConverter()` returns the source; `KnnVcConverter(device)` loads `torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True)` with `topk=4`
  - `prepare_reference(wave: Waveform) -> Waveform`: trim; under 3 s raises `InputError`; over 30 s is cut
  - `validate_sentence(text: str, language: Literal["en", "id"]) -> str`: stripped; empty, over 300 characters, or digits when `language == "id"` raise `InputError`
  - `VoiceOverService(tts: dict[str, TextToSpeech], converter: Converter)` with `speak(sentence: str, sample_path: Path, language: str) -> Waveform`; an unknown language raises `InputError`; `AudioError` becomes `InputError`

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("seconds", [0.0, 2.0])
def test_short_or_silent_sample_is_refused(seconds):
    with pytest.raises(InputError, match="at least 3 seconds"):
        prepare_reference(Waveform(tone_or_silence(seconds), 22050))

def test_long_sample_is_cut_to_30_seconds():
    assert prepare_reference(Waveform(tone(45, 22050), 22050)).duration == pytest.approx(30, abs=0.05)

@pytest.mark.parametrize("text,lang", [("   ", "en"), ("a" * 301, "en"), ("Saya punya 3 kucing", "id")])
def test_bad_sentence_is_refused(text, lang):
    with pytest.raises(InputError):
        validate_sentence(text, lang)

def test_digits_are_fine_in_english():
    assert validate_sentence(" Room 12 is open. ", "en") == "Room 12 is open."

def test_gan_converter_returns_audio(tiny_checkpoint):     # from Task 5's tiny config
    out = GanConverter(tiny_checkpoint, FakeContent(), FakeSpeaker(), FakeVocoder(), "cpu").convert(src, ref)
    assert out.sample_rate == 22050 and out.duration > 0

def test_gan_converter_rejects_other_content_model(tiny_checkpoint):
    with pytest.raises(ValueError, match="content"):
        GanConverter(tiny_checkpoint, FakeContent(spec="other:1"), FakeSpeaker(), FakeVocoder(), "cpu")
```

- [ ] **Step 2:** Run the two test files. Expected: FAIL.
- [ ] **Step 3:** Implement. `GanConverter` uses `extract_features` on the source (the same path as training) and denormalises before the vocoder. Messages are plain sentences a demo user can act on, such as "Please record at least 3 seconds of speech."
- [ ] **Step 4:** Run the tests. Expected: PASS. Commit `feat: converters and voice-over service`.

---

### Task 7: Evaluation and listening test

**Files:**
- Create: `src/vogan/evaluation.py`, `src/vogan/listening.py`, `src/vogan/adapters/scoring.py`
- Test: `tests/test_evaluation.py`, `tests/test_listening.py`

**Interfaces:**
- Consumes: `Converter`, `TextToSpeech`, `load_audio`.
- Produces:
  - protocols `SpeakerVerifier.embed(wave) -> np.ndarray`, `Transcriber.transcribe(wave, language) -> str`; adapters `WavLmVerifier(device)` (`microsoft/wavlm-base-plus-sv`) and `WhisperTranscriber(device)` (`openai/whisper-small`)
  - `Trial(speaker: str, reference: Path, scoring: Path, sentence_id: int, sentence: str)`
  - `build_trials(utt_ids: list[str], corpus_root: Path, sentences: list[str], seed: int = 1234) -> list[Trial]`: one reference and one different scoring clip per speaker, both 5 to 10 s, else the two longest
  - `assert_unseen(sentences: list[str], train_transcripts: list[str]) -> None`
  - `TrialResult(speaker, sentence_id, sim_target: float, sim_tts: float, wer: float)`
  - `evaluate(trials, converter, tts, verifier, transcriber, language, out_dir: Path) -> list[TrialResult]`: writes every wav and `results.csv`
  - `word_error_rate(expected: str, heard: str) -> float` (lowercase, punctuation removed, `jiwer.wer`)
  - `summarize(results) -> dict[str, tuple[float, float, float]]` for `sim_target`, `sim_tts`, `margin`, `win_rate` (margin above 0), `wer`: mean, low, high
  - `paired_difference(a, b, metric: str, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]`: b minus a on trials matched by (speaker, sentence_id)
  - `ceiling_similarity(trials, verifier) -> float` (reference against scoring clip)
  - `export_listening_set(runs: dict[str, Path], trials, out_dir, n_trials: int = 10, seed: int = 0) -> None`: same trials for every run, files named `clip_001.wav`..., each with `clip_001_target.wav`, plus `sheet.csv` (`clip,likeness,naturalness`) and `key.csv` (`clip,run`)
  - `summarize_ratings(sheets: list[Path], key: Path) -> dict[str, dict[str, float]]`

Confidence intervals are 95% bootstrap that resamples **speakers**, not outputs: the 10 outputs of one speaker are not independent.

- [ ] **Step 1: Write the failing tests**

```python
def test_trials_use_different_clips_and_cover_all_sentences(corpus):
    trials = build_trials(corpus.utt_ids, corpus.root, ["a", "b", "c"])
    assert len(trials) == 3 * corpus.n_speakers
    assert all(t.reference != t.scoring for t in trials)

def test_speaker_without_medium_clip_uses_two_longest(short_corpus):   # clips of 1, 2, 3 s
    t = build_trials(short_corpus.utt_ids, short_corpus.root, ["a"])[0]
    assert {t.reference.stem, t.scoring.stem} == {"utt_2s", "utt_3s"}

def test_seen_sentence_is_rejected():
    with pytest.raises(ValueError):
        assert_unseen(["Hello there."], ["hello there"])

def test_wer_ignores_case_and_punctuation():
    assert word_error_rate("Hello, there!", "hello there") == 0.0

def test_paired_difference_of_constant_gain():
    a = [TrialResult(s, i, 0.5, 0.4, 0.0) for s in "abc" for i in range(3)]
    b = [replace(r, sim_target=r.sim_target + 0.1) for r in a]
    assert paired_difference(a, b, "sim_target") == pytest.approx((0.1, 0.1, 0.1))

def test_listening_set_hides_the_run(tmp_path, two_runs):
    export_listening_set(two_runs.dirs, two_runs.trials, tmp_path, n_trials=2)
    names = [p.name for p in tmp_path.glob("*.wav")]
    assert len(names) == 8 and not any("step" in n for n in names)
```

- [ ] **Step 2:** Run the two test files. Expected: FAIL.
- [ ] **Step 3:** Implement. The TTS voice for `sim_tts` is the converter's source waveform. Both reference clips and converted audio go to the verifier at 16 kHz.
- [ ] **Step 4:** Run the tests. Expected: PASS. Commit `feat: evaluation and blinded listening test`.

---

### Task 8: Corpus, command line, demo

**Files:**
- Create: `src/vogan/corpus.py`, `src/vogan/cli.py`, `src/vogan/app.py`
- Test: `tests/test_cli.py`, `tests/test_corpus.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `ensure_corpus(data_dir: Path) -> Path`: returns the `train-clean-100` folder. Gets `libritts_train-clean-100.tar.gz` from the Hugging Face dataset `DiggerBicker/voice-clone` (strip 1); if any utterance in `configs/splits.json` lacks `.normalized.txt`, gets the official `https://www.openslr.org/resources/60/train-clean-100.tar.gz` instead. A `.done` marker is written only after extraction succeeds
  - `missing_files(root: Path, utt_ids: list[str]) -> list[str]`
  - `pick_layer(layers: list[int], utt_ids, corpus_root, tts, device) -> int`: for 50 validation-speaker utterances, score = mean DTW cost of TTS against a *different* sentence divided by cost against the same sentence; highest wins
  - `vogan.cli.main(argv: list[str] | None = None) -> int` with subcommands `prepare-data`, `pick-layer`, `build-cache --content`, `build-pairs --content`, `train --step --content`, `evaluate --system {step1,step2,step3,step4,knnvc,tts} --split {val,test} --language {en,id}`, `compare --a --b`, `listening-set`, `ratings`, `demo`; common options `--data-dir`, `--run-dir`, `--legacy-dir` given before the subcommand; `demo` takes `--indonesian` (adds the Indonesian choice after step 5) and `--share`
  - `build_app(service: VoiceOverService, languages: list[str]) -> gradio.Blocks`; shows `InputError` text to the user; states "Only upload your own voice, or one you have permission to use."; `demo` launches with `share=False` unless `--share`

- [ ] **Step 1: Write the failing tests**

```python
def test_missing_transcript_is_reported(tmp_path, corpus):
    (corpus.root / f"{corpus.utt_ids[0]}.normalized.txt").unlink()
    assert missing_files(corpus.root, corpus.utt_ids) == [corpus.utt_ids[0]]

def test_cli_rejects_unknown_step(capsys):
    with pytest.raises(SystemExit):
        main(["train", "--step", "step9", "--content", "xlsr:12"])

def test_cli_help_lists_stages(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert all(c in out for c in ("prepare-data", "build-pairs", "train", "evaluate", "demo"))
```

- [ ] **Step 2:** Run the two test files. Expected: FAIL.
- [ ] **Step 3:** Implement. `evaluate --split test` calls `assert_unseen` on the training transcripts first. Results go to `run_dir/eval/<split>-<language>/<system>/` with `summary.json` including the ceiling similarity. `compare` prints `paired_difference` for `margin`, `sim_target` and `wer`, and says "no clear difference" when the interval contains 0. Heavy model imports happen inside the subcommand that needs them.
- [ ] **Step 4:** Run the whole suite: `conda run -n speech_recognition pytest`. Expected: all PASS.
- [ ] **Step 5:** Commit `feat: command line, corpus setup and demo page`.

---

### Task 9: Colab notebook and run guide

**Files:**
- Create: `notebooks/run_colab.ipynb`
- Modify: `README.md`
- Test: `tests/test_notebook.py`

**Interfaces:**
- Consumes: the CLI of Task 8.

- [ ] **Step 1: Write the failing test**

```python
def test_notebook_only_calls_real_commands():
    cells = json.loads(Path("notebooks/run_colab.ipynb").read_text())["cells"]
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    used = set(re.findall(r"python -m vogan\.cli (?:--\S+ \S+ )*([a-z-]+)", code))
    assert {"prepare-data", "build-cache", "train", "evaluate", "compare", "demo"} <= used
    for c in used:
        with pytest.raises(SystemExit) as exit_info:
            main([c, "--help"])
        assert exit_info.value.code == 0
    assert "ghp_" not in code and "github_pat_" not in code
```

- [ ] **Step 2:** Run it. Expected: FAIL (no notebook).
- [ ] **Step 3:** Write the notebook. Setup: GPU check, mount Drive, `apt-get install espeak-ng ffmpeg`, clone the private repo with a read-only token the user stores as the Colab secret `GH_TOKEN`, `pip install -e ".[demo]"`, `pytest -m slow`. `run-dir` is `MyDrive/vogan_run`, `legacy-dir` is `MyDrive/vc_fix_run` plus `mel_speaker_encoder.pt` copied from the shared folder. Then, in order:
  1. `prepare-data`; `pick-layer` (layers 6, 9, 12, 15)
  2. Step 1, `tts` and `knnvc` on the test split
  3. `build-cache` and `train --step step2` for `xlsr:<layer>` and `hubert:9`; `evaluate --split val` both; a markdown cell stating the rule (keep XLS-R unless HuBERT is clearly better) where the user sets `CONTENT`
  4. `build-pairs` (print kept/total and play five aligned examples before training); `train --step step3`; `train --step step4`
  5. `evaluate --split test` for steps 2, 3, 4; `compare` 2 vs 3 and 3 vs 4; `listening-set`; `ratings`
  6. Step 5: `evaluate --language id` with the step 3 model; if HuBERT was chosen, first train step 3 with `xlsr:<layer>`
  7. `demo --share`
- [ ] **Step 4:** Put the same order, expected durations (about 3 hours per training run at 2.9 steps per second) and the resume instruction (rerun from the top) in `README.md`.
- [ ] **Step 5:** Run `conda run -n speech_recognition pytest`. Expected: all PASS. Commit `docs: Colab run notebook and guide`.

---

## After the plan: runs only a person can do

Training and scoring need a Colab GPU session started by the user, and the listening test needs at least 5 listeners. Indonesian training data is out of this plan: it is added only if step 5 shows it is needed.
