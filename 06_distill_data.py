import json
import modal

app = modal.App('qwen-ft-06-distill-data')
image = modal.Image.debian_slim(python_version='3.12').pip_install(
    'vllm==0.35.0', 'math-verify==0.9.0', 'datasets==5.2.0')

hf_cache = modal.Volume.from_name('hf-cache', create_if_missing=True)
results = modal.Volume.from_name('results', create_if_missing=True)

TEACHER = 'openai/gpt-oss-120b'
PROMPT = 'Solve the problem step by step. Put the final answer in \\boxed{{}}.\n\n{q}'


@app.function(gpu='H100', image=image, timeout=3 * 3600,
              volumes={'/root/.cache/huggingface': hf_cache,
                       '/results': results})
def distill():
    from datasets import load_dataset
    from math_verify import parse, verify
    from vllm import LLM, SamplingParams

    gsm = load_dataset('openai/gsm8k', 'main', split='train')
    math = load_dataset('DigitalLearningGmbH/MATH-lighteval', split='train')

    questions = [r['question'] for r in gsm] + [r['problem'] for r in math]
    golds = ([r['answer'].split('####')[-1].strip() for r in gsm] + [r['solution'] for r in math])

    llm = LLM(TEACHER, max_model_len=8192)
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=4096, seed=0)
    msgs = [[{'role': 'user', 'content': PROMPT.format(q=q)}] for q in questions]
    outs = llm.chat(msgs, sp, chat_template_kwargs={'enable_thinking': False})

    print(outs[0].outputs[0].text[:1500])
    kept = 0

    with open('/results/distill_traces.jsonl', 'w') as f:
        for q, g, o in zip(questions, golds, outs):
            text = o.outputs[0].text
            if 'assistantfinal' not in text:   
                continue
            answer = text.split('assistantfinal')[-1].strip()  
            if verify(parse(g), parse(answer)):
                f.write(json.dumps({'messages': [
                    {'role': 'user', 'content': PROMPT.format(q=q)},
                    {'role': 'assistant', 'content': answer}]}) + '\n')
                kept += 1

    results.commit()
    print(f'RESULT kept {kept} of {len(questions)} traces')


@app.local_entrypoint()
def main():
    distill.remote()
