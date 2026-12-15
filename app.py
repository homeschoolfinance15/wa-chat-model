"""Gradio UI: Next message / Who's next / Simulate (spec §8.3).

Colab:  notebooks/play.ipynb builds and launches it (deployment option 1).
GPU box: python app.py [--config config.yaml] [--port 7860] [--no-share]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def build(cm):
    import gradio as gr
    import pandas as pd
    from infer import MODES

    first = cm.messages[0]["ts"][:10]
    last = cm.messages[-1]["ts"][:10]

    def load_ctx(start, end, n):
        try:
            return cm.context_between(start or None, end or None, int(n))
        except ValueError:
            raise gr.Error("Dates must look like YYYY-MM-DD or YYYY-MM-DD HH:MM")

    def do_next(ctx, speaker, n, temp):
        if not speaker:
            raise gr.Error("Pick a member")
        outs = cm.predict_next(ctx, speaker, n=int(n), temperature=temp)
        return "\n\n".join(f"{i}. {speaker}: {o}" for i, o in enumerate(outs, 1))

    def do_who(ctx, k):
        ranked = cm.next_speaker(ctx, top_k=int(k))
        return pd.DataFrame({"member": [n for n, _ in ranked], "probability": [round(p, 4) for _, p in ranked]})

    def do_sim(ctx, opener, turns, temp):
        turns_ = cm.simulate_detailed(ctx or None, opener=opener or None, turns=int(turns), temperature=temp)
        rows = ([["(opener)", opener]] if opener else []) + [[t["speaker"], t["text"]] for t in turns_]
        return pd.DataFrame(rows, columns=["speaker", "message"])

    with gr.Blocks(title="Group chat model") as demo:
        gr.Markdown("## Group chat model\nLoad real context from a date range, or paste/edit any `Name: text` transcript. "
                    "Raw lines copied from a WhatsApp export also work.")
        with gr.Row():
            start = gr.Textbox(label=f"From (YYYY-MM-DD [HH:MM]), earliest {first}", value="", scale=2)
            end = gr.Textbox(label=f"To, latest {last}", value=last, scale=2)
            n_ctx = gr.Slider(5, 120, value=cm.ic["context_messages"], step=1, label="Max messages", scale=2)
            load = gr.Button("Load", scale=1)
        ctx = gr.Textbox(label="Context", lines=14, value=cm.context_before(last, 30))
        load.click(load_ctx, [start, end, n_ctx], ctx)
        with gr.Row():
            mode = gr.Radio(list(MODES), value="normal", label="Mode")
            temp = gr.Slider(0.1, 1.5, value=cm.ic["temperature"], step=0.05, label="Temperature")
        mode.change(lambda m: MODES[m], mode, temp)

        with gr.Tab("Next message"):
            speaker = gr.Dropdown(cm.members, label="Member", value=cm.members[0])
            n = gr.Slider(1, 8, value=5, step=1, label="Candidates")
            go = gr.Button("Predict", variant="primary")
            out = gr.Textbox(label="Likely next messages", lines=10)
            go.click(do_next, [ctx, speaker, n, temp], out)

        with gr.Tab("Who's next"):
            k = gr.Slider(3, len(cm.members), value=5, step=1, label="Top k")
            go2 = gr.Button("Rank", variant="primary")
            bars = gr.BarPlot(x="member", y="probability", sort="-y", label="Next speaker", y_lim=[0, 1])
            go2.click(do_who, [ctx, k], bars)

        with gr.Tab("Simulate"):
            opener = gr.Textbox(label="Opener (optional)", placeholder=f"{cm.members[0]}: guys I just quit my job")
            turns = gr.Slider(5, 30, value=15, step=1, label="Messages to generate")
            go3 = gr.Button("Simulate", variant="primary")
            sim = gr.Dataframe(headers=["speaker", "message"], wrap=True, label="Thread")
            go3.click(do_sim, [ctx, opener, turns, temp], sim)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-share", action="store_true")
    args = ap.parse_args()
    from infer import ChatModel
    cm = ChatModel(args.config)
    share = cm.cfg.get("ui", {}).get("share", False) and not args.no_share
    if share:
        print("NOTE: share=True makes a temporary public gradio.live link. It serves a model trained on private "
              "chats: don't post it anywhere.")
    build(cm).queue().launch(share=share, server_port=args.port)


if __name__ == "__main__":
    main()
