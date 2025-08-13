import argparse, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--num_return_sequences", type=int, default=1)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path)

    gen = pipeline("text-generation", model=model, tokenizer=tok, device_map="auto")

    out = gen(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        num_return_sequences=args.num_return_sequences,
        do_sample=True,
        eos_token_id=tok.eos_token_id,
    )
    for i, o in enumerate(out, 1):
        print(f"\n=== Sample {i} ===\n{o['generated_text']}")

if __name__ == "__main__":
    main()
