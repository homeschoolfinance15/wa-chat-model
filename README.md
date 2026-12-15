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

## Use it with your own chat (step by step)

No coding or local setup needed: everything runs in Google Drive and free Google Colab. Plan on about 3 hours, mostly waiting on the GPU.

**You need:** an Android phone with the WhatsApp chat, a Google account with ~10 GB free in Drive (the trained model is ~8 GB), and a group chat with at least a few thousand messages.

> **Ask your group first.** The model learns from everyone's messages and can repeat real ones word for word. Make sure the people in the chat are okay with it, and keep the model and the app link private.

### 1. Export the chat

1. On your **Android** phone, open the group in WhatsApp.
2. Tap **⋮ → More → Export chat → Include media**.
3. Save the file to Google Drive, or send it to yourself and download it.

WhatsApp names the file something like `WhatsApp Chat with Family.zip`. **Rename it to exactly `WhatsApp.zip`.** The notebooks only look for that name.

iPhone exports aren't supported yet: their lines are formatted differently (`[date, time] Name: …`), and the parser will find 0 messages.

### 2. Get the code

1. On this repo's GitHub page, click **Code → Download ZIP**.
2. Unzip it. You get a folder named `wa-chat-model-main`.

### 3. Put everything in Google Drive

1. In **My Drive**, create a folder named exactly **`wa-chat-model`**. The notebooks look for this name.
2. Upload the **contents** of `wa-chat-model-main` into it, not the folder itself. The result should look like `My Drive/wa-chat-model/src/`, `My Drive/wa-chat-model/notebooks/`, `My Drive/wa-chat-model/config.yaml`, …
3. Upload `WhatsApp.zip` into the same `wa-chat-model` folder. Directly in **My Drive** also works.

```
My Drive/
└── wa-chat-model/
    ├── WhatsApp.zip        ← your renamed export (or put it directly in My Drive)
    ├── config.yaml
    ├── notebooks/
    ├── src/
    └── …
```

### 4. Check `config.yaml` (most people can skip this)

Open `config.yaml` in Drive with a text editor (or download it, edit, and re-upload):

- **Day-first dates** (31/12/24, used in most countries outside the US): set `parse.date_format: "%d/%m/%y"`.
- **24-hour time** (21:30 instead of 9:30 PM): set `parse.time_format: "%H:%M"`.
- **Languages:** set `media.whisper_languages` to your chat's languages, like `[en]` or `[en, es]`, or `[]` to auto-detect.
- **Small chat?** Members need 40+ messages to get their own reply examples (`dataset.min_msgs_for_target`). Lower it for a smaller group.

### 5. Run `media_pipeline.ipynb` (~1 hour)

1. In Drive, open `wa-chat-model/notebooks/media_pipeline.ipynb`. If it doesn't open in Colab, right-click it and choose **Open with → Google Colaboratory**. If Colab isn't listed, use **Connect more apps** to add it.
2. Choose **Runtime → Change runtime type → T4 GPU → Save**.
3. Choose **Runtime → Run all**.
4. When it asks **"Permit this notebook to access your Google Drive files?"**, click **Connect to Google Drive** and allow access.
5. Check the **parse** output: the sender list and date range should look like your chat. If it says 0 messages, see *Troubleshooting* below.

This step reads the chat, transcribes voice notes and videos, captions photos, and builds the training data. It is resumable: if Colab disconnects, run all again and it continues where it stopped.

### 6. Run `train.ipynb` (~1.5 hours)

1. Open `notebooks/train.ipynb`, set the runtime to **T4 GPU** again, and choose **Run all**. Approve Drive access.
2. Leave the tab open while it trains. It prints the base model's score, trains, then prints `group-base val loss X vs base Y: BEATS base` and saves the model to `wa-chat-model/models/group-base`.

To halve the time, set `train.stage1.num_epochs: 1` in `config.yaml` first. In the first run, the best checkpoint came after about one epoch anyway.

### 7. Run `play.ipynb` and open the app

1. Open `notebooks/play.ipynb` on a **T4 GPU** runtime.
2. Run the first three cells one by one (setup, install, load). The third prints a sample prediction.
3. Skip the **Eval** cell for now (it takes 20–40 minutes; run it later for a full report and a blind test).
4. Run the last cell, **UI**. It shows the app inside the notebook and prints a link like `https://….gradio.live`.

In the app:
- **Next message:** pick a member to see 5 things they might say next.
- **Who's next:** ranks who's likely to reply.
- **Simulate:** type an opener like `Name: guys I just quit my job` and watch the group react.

The link stays up only while that last cell is running. Anyone with the link can use a model trained on your private chat, so don't post it.

### Troubleshooting

| problem | fix |
|---|---|
| `FileNotFoundError` for the zip | the export isn't named exactly `WhatsApp.zip`, or isn't in `My Drive/wa-chat-model/` or `My Drive/` |
| `%cd` fails / `config.yaml` not found | the Drive folder isn't named exactly `wa-chat-model`, or the repo files are one folder too deep (`wa-chat-model/wa-chat-model-main/…`) |
| parse finds 0 messages | wrong `date_format` / `time_format` for your phone, or it's an iPhone export |
| "Cannot connect to GPU backend" | Colab's free GPU quota ran out; try again in a few hours |
| Colab disconnected mid-run | rerun the notebook. Media → text resumes where it stopped; training restarts from the beginning |
| Drive is full | the merged model needs ~8 GB free |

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

New to this? Follow [Use it with your own chat (step by step)](#use-it-with-your-own-chat-step-by-step) above. This section is the short version, with an optional local setup.

```bash
# local: stages 1 and 3 (stage 3 works before stage 2, with bare [photo]-style tags)
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pyyaml "transformers>=4.57" tokenizers
.venv/bin/python src/parse.py --zip ~/Downloads/WhatsApp.zip
.venv/bin/python src/build_dataset.py --preview 30

scripts/bundle_for_drive.sh       # -> dist/wa-chat-model/ (code + config + WhatsApp.zip + parsed data)
```

Upload `dist/wa-chat-model/` to **My Drive**, so it lives at `MyDrive/wa-chat-model`. Without a local Python setup, you can also upload this repo's files to `MyDrive/wa-chat-model` and put the export, renamed to exactly `WhatsApp.zip`, either in that folder or directly in My Drive: the notebooks look in both places. Then run the notebooks in Colab in this order, each on a **T4 GPU** runtime:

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
