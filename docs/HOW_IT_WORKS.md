# How it works

This project fine-tunes one language model on a WhatsApp group chat so it can write the next message *as* any member, guess who talks next, and simulate whole threads. This page explains the pipeline end to end: what the model sees, how it is trained, and how the app uses it.

Examples on this page use made-up names and messages.

## 1. From export to transcript

**Parse (`src/parse.py`).** A WhatsApp Android export is a `.txt` file plus media files. The parser reads each `M/D/YY, H:MM AM - Name: text` header and joins multi-line messages. It drops system lines, deleted messages and "Waiting for this message" placeholders, and links each attachment to its message. Unsaved contacts (bare phone numbers) become `Guest 1`, `Guest 2`, … and `speakers.yaml` can merge one person who appears under two names.

**Media → text (`src/media_to_text.py`).** A text model can't see photos or hear voice notes, so they are turned into text first, locally on the Colab GPU:

- voice notes, audio and video soundtracks → **Whisper large-v3** transcripts (restricted to the chat's languages, primed with the chat's own vocabulary)
- photos, stickers and video frames → short captions from **Qwen3-VL-4B-Instruct**

Results are cached in `data/interim/media_text.jsonl`, so the step is resumable and only new files are processed on a rerun.

**Render (`src/render.py`).** Everything becomes one plain-text transcript format. This exact code builds both the training data and the prompts at inference time, so the two can never drift apart:

```
--- Sat 2025-03-08 21:14 ---
Dani: who's coming saturday
Maya: me 🙋
[2h later]
Sam: [voice note 0:12] yeah I'm in, can someone pick me up
Maya: [photo: a pizza with half the slices gone] this is what's left
```

- `--- date ---` starts a new conversation (a gap of 6+ hours)
- `[2h later]` marks shorter gaps (45+ minutes), so the model learns pacing
- media shows up as a tag with its transcript or caption; long transcripts are cut at 120 words

## 2. Two kinds of training examples (`src/build_dataset.py`)

The model is trained on two kinds of examples, mixed together.

**A. Transcript chunks (continued pretraining).** Conversations are packed into chunks of up to 1,024 tokens with 25% overlap, and the model learns to predict *every* token. This teaches the group as a whole: topics, slang, emoji habits, running jokes, how fast people reply, and who tends to answer whom. These chunks are never rebalanced, so the model also learns how often each person really speaks. That matters for "who's next".

**B. Replies (supervised fine-tuning).** For each message from an eligible member, with at least 40 messages, the prompt is the previous ~30 messages of that conversation plus a new line with the speaker's name, and the target is what they actually wrote:

```
prompt:      …Maya: [photo: a pizza with half the slices gone] this is what's left
             Dani:
completion:   bro you ate 5 slices
```

Only the completion counts toward the loss; the prompt tokens are masked with `-100`. This is the classic prompt/completion SFT setup, and it is what ties a *name* to a *voice*: the model learns that after `Dani:` comes something Dani would say.

**Balancing.** In a group chat a few people send most of the messages. To stop them from drowning out everyone else, each eligible member's replies are resampled toward the median count: heavy posters are subsampled, and quiet members are repeated, at most 3×. The table is saved to `data/processed/balance_report.md`.

**Mix.** Replies are short (~7 tokens on average), so even balanced, they carry about 20% of the loss tokens and the transcript chunks about 80%.

**Split by time.** The last ~10% of the chat, snapped to the start of a conversation, is held out as validation. The model is always judged on messages from *after* everything it trained on, which is a much more honest test than a random split.

## 3. Training (`src/train.py`)

**Why a base model.** The starting point is `Qwen/Qwen3-4B-Base`: a pretrained model that has *not* been turned into an assistant. An instruct/chat model is pulled toward being polite and helpful. A base model just continues text, which is exactly what imitating a group chat needs. There is no chat template and no system prompt; the model only ever sees transcripts.

**QLoRA.** The 4B model is loaded in 4-bit (NF4 via bitsandbytes) and frozen. Small trainable LoRA matrices (rank 16) are added to every attention and feed-forward projection, about 33M trainable parameters, or 0.8% of the model. This is what lets training fit on a free 16 GB T4.

**The run.** Learning rate 1e-4 with cosine decay, an effective batch of 16 sequences, fp16, and 2 epochs (376 steps). Every 50 steps the model is scored on the held-out data, and the best checkpoint is kept, not the last one. In the first run the best point came at step 200, about one epoch: after that validation loss crept up as the model began to memorize.

**Merge.** The LoRA weights are folded into the base weights and saved as a normal 16-bit model, `models/group-base` (~8 GB). Inference then needs no adapter handling at all.

**In one line:** continued pretraining plus SFT on a base model, done with QLoRA. There's no RLHF or DPO stage. The model's only objective is to reproduce what was really said.

## 4. Using the model (`src/infer.py`, `app.py`)

**Predict the next message from a member.** Take the conversation, add a new line containing just `Name:`, and let the model continue until it writes a newline (the end of one message). Do that 5 times with some randomness (temperature 0.8, top-p 0.95) and remove duplicates. If the conversation is too long for the context window, the oldest lines are dropped. The Mode buttons in the app change the temperature: typical 0.5, normal 0.8, wild 1.0.

**Who speaks next.** Instead of generating text, score how likely each eligible member's `Name:` is as the start of the next line. The model's probabilities for each name's tokens are multiplied together, then normalized over all members, which gives a ranking with percentages.

**Simulate a thread.** Repeat: pick the next speaker by sampling from those percentages, generate their message, append it to the transcript, and continue. Seed it with an opener such as `Maya: guys I just quit my job`.

All three functions use the same single model. A member's voice comes entirely from their name in the prompt, so members with more messages sound more distinct.

## 5. Evaluation (`src/eval.py`)

`play.ipynb` can write `outputs/eval_report.md` with:

- **validation loss / perplexity**: base model vs group-base, overall and per member
- **next-speaker accuracy**: top-1 and top-3, compared with two simple guesses: "the most active member overall" and "the most active member in the last 20 messages"
- **memorization**: how often generated messages copy 10+ consecutive words from the training period. A model trained on a few thousand messages will repeat some real messages, so treat everything it produces as private.
- **a blind test**: for each question, one real message and two generated ones; people guess which is real. `blind_test_key.md` has the answers.

## 6. Privacy

The chat text, media transcripts and captions, the trained adapter and the merged model all contain private messages. They live only in `data/`, `adapters/`, `models/` and `outputs/`, which `.gitignore` keeps out of git, and in your own Drive. Everything runs locally or in your own Colab session; no cloud API sees the chat (`media.use_api: false`). The Gradio share link is public to anyone who has it, so don't post it.
