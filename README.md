<img src="assets/icon.svg" width="64" height="64" alt="">

# Group-chat model

Turns an exported WhatsApp group chat (text + media) into a fine-tuned base LLM that can:

1. **Predict the next message** from a given member, in their voice
2. **Rank who speaks next**
3. **Simulate a thread** from an opener like `Name: guys I just quit my job`

One LoRA learns the whole group and is merged into the base model as **group-base**. Every member's voice comes from that one model: the prompt ends with `Name:`, and the model continues as that person.

## How it works, in short

1. **Chat → transcript.** The export is parsed into messages. Voice notes and videos are transcribed (Whisper), and photos and stickers are captioned (a local vision model), so media becomes text. Everything is rendered in one transcript format: `Name: message` lines with date headers and `[3h later]` gap markers.
2. **Two kinds of training examples.** *Transcript chunks* with the loss on every token (continued pretraining: the group's flow, slang, who replies to whom). *Replies*: the context plus `Name:` as the prompt, with the loss on the reply only (SFT: each person's voice). Replies are balanced across members so the loudest posters don't dominate.
3. **QLoRA on a base model.** `Qwen3-4B-Base` is loaded in 4-bit, and a rank-16 LoRA on all attention and MLP projections (~33M trainable parameters, ~0.8%) is trained with a Hugging Face `Trainer`. The best checkpoint by validation loss is kept and merged into a standalone 16-bit model.
4. **Prediction is just continuation.** To speak as someone, the app ends the prompt with their name plus a colon and samples until the newline. To guess who's next, it compares the probability of each member's `Name:` as the next line.

No chat template, no instruct model, no preference tuning: it imitates real messages. The full walkthrough is in [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

## Results (first run, free Colab T4)

| | value |
|---|---|
| Data | ~4.2k messages, 25 senders, 16 with enough messages for reply targets; 3,003 train examples, ~99k loss tokens |
| Training | 2 epochs (376 steps), ~1.5 h on a T4; best checkpoint at step 200 (~1 epoch) |
| Validation loss (last ~10% of the chat, by time) | base **2.75** (ppl 15.7) → group-base **2.38** (ppl 10.8) |
| Per member (reply loss) | all 16 eligible members improved, from −1% to −24% (most −6% to −18%) |

Validation loss started creeping back up in the second epoch, so `train.stage1.num_epochs: 1` would give the same model in about half the time. Only 169 of 512 media files were described in this run (a CUDA-library issue in Colab, now fixed in `media_pipeline.ipynb`). Rerunning the media step and retraining should help further.

## Repo layout

```
config.yaml              every setting (paths, parsing, media, dataset, training, inference, eval)
speakers.example.yaml    copy to speakers.yaml (git-ignored) to merge or rename members
src/parse.py             stage 1: WhatsApp export -> data/interim/messages.jsonl
src/media_to_text.py     stage 2: voice/video -> Whisper transcripts, images/stickers -> captions
src/render.py            the transcript format (shared by training data and prompts)
src/build_dataset.py     stage 3: train/val examples + speaker balancing
src/lm.py                model loading, tokenization/masking, loss eval, sampling
src/train.py             stage 4: QLoRA training + merge into models/group-base
src/infer.py             ChatModel: predict_next, next_speaker, simulate
src/eval.py              eval report, next-speaker accuracy, memorization check, blind test
app.py                   Gradio UI
notebooks/               Colab: media_pipeline -> train -> play
scripts/bundle_for_drive.sh   package code + export for Google Drive
docs/HOW_IT_WORKS.md     the full explanation
```

> **Privacy.** Chat text, transcripts, captions, adapters, and merged models are all private data. A model trained on ~4k messages memorizes and repeats real messages. `.gitignore` excludes `data/`, `outputs/`, `adapters/`, `models/`, `dist/`, `*.zip`, `*.jsonl`, weights, and `speakers.yaml`. Keep them local or in your private Drive. All models run locally or in your own Colab, and no cloud API is called (`media.use_api: false`).

## Pipeline

| Stage | Command | Runs on | Output |
|---|---|---|---|
| 1. Parse | `src/parse.py` | laptop | `data/interim/messages.jsonl`, `missing_media.txt` |
| 2. Media → text | `src/media_to_text.py` | Colab GPU | `data/interim/media_text.jsonl` (resumable) |
| 3. Dataset | `src/build_dataset.py` | laptop or Colab | `data/processed/{train,val}.jsonl`, `balance_report.md` |
| 4. Group model | `src/train.py stage1` | Colab GPU | `adapters/shared/`, `models/group-base/`, `adapters/stage1_metrics.json`, `adapters/manifest.json` |
| 5. Inference + UI | `src/infer.py`, `app.py` | Colab GPU | |
| 6. Eval | `src/eval.py` | Colab GPU | `outputs/eval_report.md`, `blind_test.md`, `blind_test_key.md` |

Notebooks: `notebooks/media_pipeline.ipynb` covers stages 1–3, `train.ipynb` covers 4, and `play.ipynb` covers eval and the UI.

### The format the model learns

`src/render.py` is the single source of the transcript format. `build_dataset.py` uses it for training data and `infer.py` uses it for prompts, so the two can't drift apart:

```
--- Thu 2024-04-12 22:38 ---
Name: text ⏎ second line of the same message
Name: [voice note 0:42] transcript…
[1h later]
Name: [photo: screenshot of a tweet about rent prices] caption
Name: [video 0:15: guys dancing at a wedding | audio: …]
Name: [sticker: skull laughing]
Name: [poll: Pizza or sushi tonight? | pizza / sushi / both]
```

### Two kinds of training examples (stage 3)

- **A: transcript chunks.** Up to `dataset.max_tokens` tokens (1,024 as set for a T4), packed sessions, 25% overlap, loss on every token. These teach the group's flow and the *real* frequency of who speaks next, and are never rebalanced.
- **B: per-speaker replies.** The prompt is the session context plus `Name:`, and the loss covers the reply only (the prompt is masked with -100). Members with ≥ `min_msgs_for_target` messages are balanced to the median count. Heavy posters are subsampled. Quiet members are oversampled, capped at `max_oversample` (3×). The table is printed and saved to `balance_report.md`.
- **Mix:** reply targets are short (~7 tokens), so balanced B carries ~20k loss tokens against ~77k for A, about 20/80. `mix_ratio` is applied as a ceiling on B; A is never cut. If the eval shows quiet members improving much less than heavy posters, raise `max_oversample`.
- **Split:** by time. The last ~10% of messages (snapped to a session start) is validation for both A and B.

## Run it

```bash
# local: stages 1 and 3 (stage 3 works before stage 2, with bare [photo]-style tags)
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pyyaml "transformers>=4.57" tokenizers
.venv/bin/python src/parse.py --zip ~/Downloads/WhatsApp.zip
.venv/bin/python src/build_dataset.py --preview 30

scripts/bundle_for_drive.sh       # -> dist/wa-chat-model/ (code + config + WhatsApp.zip + parsed data)
```

Upload `dist/wa-chat-model/` to **My Drive**, so it lives at `MyDrive/wa-chat-model`. Without a local Python setup, you can also upload this repo's files to `MyDrive/wa-chat-model` and put `WhatsApp.zip` either in that folder or directly in My Drive: the notebooks look in both places. Then run the notebooks in Colab in this order, each on a **T4 GPU** runtime:

1. **`media_pipeline.ipynb`** (T4 is fine): parse, transcribe and caption media, review the spot check, rebuild the dataset with media text
2. **`train.ipynb`** (T4 is fine; about 1.5 h): training and the loss curve
3. **`play.ipynb`**: a quick prediction, the eval report and blind test (20–40 min, optional), then the Gradio app

Disk: `models/group-base` is ~8 GB in Drive (4B model, 16-bit). Checkpoints go to Colab's local disk (`/content/checkpoints`).

### Training details

- **Base model:** `Qwen/Qwen3-4B-Base` (sized for a free T4; on an L4/A100 you can use `Qwen/Qwen3-8B-Base`), loaded in 4-bit. Qwen3.5 has 4B and 9B, and its 9B is a hybrid linear-attention multimodal model, a riskier target. If you change the model, set it in both `train.base_model` and `dataset.tokenizer`, then rebuild the dataset.
- **Training:** transformers + PEFT (`train.backend: hf`; set it to `unsloth` to use Unsloth if installed) with a Hugging Face `Trainer` and `DataCollatorForSeq2Seq`, which keeps each example's `-100` labels. Before training it logs the base model's val loss (overall and per speaker). It then trains, keeps the best checkpoint by val loss, saves `adapters/shared/`, and merges it into `models/group-base/` (16-bit).
- **Hyperparameters (as run):** LoRA r=16, alpha 32, dropout 0.05 on `q/k/v/o/gate/up/down_proj`; learning rate 1e-4, cosine, 5% warmup, weight decay 0.01; batch 4 × grad-accum 4 = 16; 1,024-token sequences; paged 8-bit AdamW; gradient checkpointing; eval every 50 steps.
- **T4 notes:** the T4 has no native bfloat16. Recent PyTorch reports `is_bf16_supported()` as true through slow emulation, so `src/lm.py` asks for native support only (`including_emulation=False`) and the T4 trains in fp16. Batch size 1 is much slower with 4-bit weights (each layer call pays a fixed dequantization cost), so keep batch 4 with 1,024-token chunks.

### Inference (`src/infer.py`)

| call | what it does |
|---|---|
| `predict_next(ctx, speaker)` | ends the prompt with `Name:` and samples that member's next message |
| `next_speaker(ctx)` | scores `Name:` log-probs, softmax over eligible members |
| `simulate(ctx, opener, turns)` | per turn: sample the speaker from `next_speaker` (temperature 0.7), then generate their message |

```python
from infer import ChatModel
cm = ChatModel()
ctx = cm.context_before("2024-04-12 23:00", n=40)    # or paste "Name: text" lines / raw export lines
cm.predict_next(ctx, "Some Member", n=5)             # temperature 0.8; MODES: typical 0.5 / wild 1.0
cm.next_speaker(ctx)                                 # [(name, prob), ...]
cm.simulate(ctx, opener="Another Member: guys I just quit my job", turns=15)
```

Generation: `top_p 0.95`, `repetition_penalty 1.05`, `max_new_tokens 120`, stop at the newline.

## Deployment

Every option uses the same model: `models/group-base`.

**1. Colab + Gradio (default).** Run `play.ipynb`. With `ui.share: true` it prints a temporary public `gradio.live` link. It serves a model trained on private chats, so don't post it. Nothing keeps running once the session closes.

**2. Always-on API on a rented GPU (vLLM).**

```bash
vllm serve models/group-base
```

Call the OpenAI-compatible **completions** endpoint (not chat). Pass the rendered transcript ending in `Name:` as `prompt` and set `stop=["\n"]`. Put a thin FastAPI wrapper in front that builds prompts with `src/render.py`, and protect it with auth since it serves private data.

**3. Fully local (no GPU rental).** Use llama.cpp / Ollama:

```bash
python convert_hf_to_gguf.py models/group-base --outfile group-base-f16.gguf
./llama-quantize group-base-f16.gguf group-base-Q4_K_M.gguf Q4_K_M
```

- **llama.cpp server:** serve `group-base-Q4_K_M.gguf` and call `/completion` with the rendered transcript.
- **Ollama:** one Modelfile with `FROM ./group-base-Q4_K_M.gguf`. Call `/api/generate` with `"raw": true` so Ollama doesn't wrap the prompt in a chat template.

This is slower than a GPU, but free, and the data never leaves the machine.

*Not built yet (spec §8.4, optional):* a chat assistant in front that exposes the three functions as tools, for questions like "how would the group react if I said I'm moving?".

## Rerun on a new export

A fresh export of the same chat next month works like this:

1. Point `paths.zip` at the new export. Delete `data/raw/` so stage 1 re-extracts.
2. Run `src/parse.py --zip <new zip>`. Check the type counts, senders, and `missing_media.txt`.
3. Run stage 2 again. It skips media files already described in `media_text.jsonl` and only processes new ones.
4. Rebuild the dataset, then retrain (`train.ipynb`), then eval.

For a **different chat**, also:

- Delete `data/interim/media_text.jsonl` (the cache is keyed by filename), `adapters/`, and `models/`.
- Check `parse.date_format` / `time_format`: `%d/%m/%y` for day-first locales, `%H:%M` for 24-hour exports. The header regex already handles 12h/24h times and the U+202F narrow no-break space before AM/PM. iPhone exports (`[date, time] Name: …`) aren't supported yet.
- Set `media.whisper_languages` to the chat's languages.
- Copy `speakers.example.yaml` to `speakers.yaml` to merge one person who appears under two names. Unsaved contacts (bare phone numbers) are automatically renamed `Guest 1`, `Guest 2`, …

## Known limits

- ~4.2k messages is enough to learn tone, slang, who replies to whom, and recurring jokes. It is **not** enough for reliable facts about people or events. For "what did we decide about X", search `messages.jsonl` instead.
- 566 messages are `[media]` placeholders, older media WhatsApp didn't export. The model will sometimes predict a bare `[media]`.
- Members with fewer than ~50 messages won't have a distinct voice. Members under 40 get no reply examples; they still appear in context.
- 69 "Waiting for this message" lines (messages that never decrypted on the exporting phone) are dropped along with deleted messages.
- Whisper struggles with very short voice notes, Yiddish, and imitated accents. Review the stage 2 spot check.
- Every member shares one model. A member's voice comes from their name in the prompt, so quieter members sound less distinct than heavy posters.
